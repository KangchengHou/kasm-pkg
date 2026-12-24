"""Compact, reusable LD panels with alignment performed at analysis time."""

from __future__ import annotations

import functools
import mmap
import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

import numpy as np
import polars as pl
import scipy.sparse as sps
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from kasm.dataset import parse_variant_ids

_CHUNK = struct.Struct("<8sQQ")
_LOCAL_HEADER = struct.Struct("<4s2B4HL2L2H")
_CHUNK_MAGIC = b"KASMLD1\0"
_I4 = np.dtype("<i4")
_F8 = np.dtype("<f8")
# Most LD entries one compiled pass of PanelBlocks.scaled_ldms aligns, counted
# by an upper bound, unless one gene alone has more.
_ALIGN_ENTRIES = 1 << 22


def _variant_id_array(variant_ids) -> np.ndarray:
    canonical = parse_variant_ids(variant_ids)["variant"]
    return np.asarray(canonical.to_list(), dtype=object)


class LDM:
    """A gene-level LD matrix with sparse, matrix-like operations.

    The sparse-plus-rank-one storage is deliberately private.  Callers can
    multiply, scale, subset, inspect the diagonal, or materialize the matrix
    without depending on that representation.
    """

    __slots__ = ("_mean", "_sparse", "n_covered")

    def __init__(self, S: sps.csr_matrix, v: np.ndarray, n_covered: int | None = None):
        self._sparse = S
        self._mean = v
        self.n_covered = S.shape[0] if n_covered is None else int(n_covered)

    @staticmethod
    def identity(m: int) -> LDM:
        return LDM(sps.eye(m, format="csr"), np.zeros(m), n_covered=0)

    def scale(self, d: np.ndarray) -> LDM:
        sparse = self._sparse
        rows = np.repeat(np.arange(sparse.shape[0]), np.diff(sparse.indptr))
        data = sparse.data * (d[rows] * d[sparse.indices])
        return LDM(
            sps.csr_matrix(
                (data, sparse.indices.copy(), sparse.indptr.copy()), shape=sparse.shape
            ),
            d * self._mean,
            self.n_covered,
        )

    def subset(self, indices) -> LDM:
        """Return the principal submatrix at *indices*, in the given order."""
        indices = np.asarray(indices, dtype=np.intp)
        return LDM(
            self._sparse[indices, :][:, indices].tocsr(),
            self._mean[indices],
            min(self.n_covered, len(indices)),
        )

    @property
    def shape(self) -> tuple[int, int]:
        return self._sparse.shape

    def __matmul__(self, other: np.ndarray) -> np.ndarray:
        """Multiply by a vector or a matrix whose columns are vectors."""
        from kasm import _core

        other = np.asarray(other)
        sparse = self._sparse
        # SciPy's own CSR product, summed in the same order, without its
        # per-call dispatch, which dominates on a gene's small LD.
        product = _core.sparse_product(
            sparse.indptr,
            sparse.indices,
            sparse.data,
            np.ascontiguousarray(other, dtype=float),
            sparse.shape[1],
        )
        mean_product = self._mean @ other
        if other.ndim == 1:
            product -= self._mean * mean_product
        else:
            product -= self._mean[:, None] * mean_product
        return product

    def diag(self) -> np.ndarray:
        """Return the matrix diagonal without materializing the matrix."""
        return self._sparse.diagonal() - self._mean**2

    def is_diagonal(self) -> bool:
        """Whether no two variants are correlated, as for a gene without LD."""
        each = np.arange(self.shape[0])
        return (
            not self._mean.any()
            and np.array_equal(self._sparse.indices, each)
            and np.array_equal(self._sparse.indptr[:-1], each)
        )

    def quadform(self, design: np.ndarray) -> np.ndarray:
        """Return ``design.T @ self @ design`` with one sparse multiply."""
        design = np.asarray(design)
        return design.T @ (self @ design)

    def stored_upper_pairs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return stored upper-triangle pair coordinates and LD values.

        This supports panel-compression diagnostics without exposing the
        sparse-plus-rank-one representation to the caller.
        """
        stored = self._sparse.tocoo()
        upper = stored.row < stored.col
        left = stored.row[upper]
        right = stored.col[upper]
        values = stored.data[upper] - self._mean[left] * self._mean[right]
        return left, right, values

    def toarray(self) -> np.ndarray:
        return self._sparse.toarray() - np.outer(self._mean, self._mean)

    def __repr__(self) -> str:
        return (
            f"LDM(m={self._sparse.shape[0]}, stored.nnz={self._sparse.nnz}, "
            f"rank_one.nz={int(np.count_nonzero(self._mean))})"
        )


def _pack_chunk(matrix: sps.spmatrix, vector: np.ndarray) -> bytes:
    matrix = matrix.tocsr()
    matrix.sort_indices()
    n, m = matrix.shape
    if n != m:
        raise ValueError(f"LD matrix is not square: {matrix.shape}")
    if n > np.iinfo(np.int32).max or matrix.nnz > np.iinfo(np.int32).max:
        raise ValueError("LD matrix exceeds the format's int32 CSR limits")
    return b"".join(
        (
            _CHUNK.pack(_CHUNK_MAGIC, n, matrix.nnz),
            np.asarray(matrix.indptr, dtype=_I4).tobytes(),
            np.asarray(matrix.indices, dtype=_I4).tobytes(),
            np.asarray(matrix.data, dtype=_F8).tobytes(),
            np.asarray(vector, dtype=_F8).tobytes(),
        )
    )


def _chunk_shape(payload: bytes) -> tuple[int, int]:
    """A matrix chunk's rows and stored entries, after checking its header."""
    if len(payload) < _CHUNK.size:
        raise ValueError("truncated LDM matrix chunk")
    magic, n, nnz = _CHUNK.unpack_from(payload)
    if magic != _CHUNK_MAGIC:
        raise ValueError("invalid LDM matrix chunk")
    expected = _CHUNK.size + (n + 1 + nnz) * 4 + (nnz + n) * 8
    if len(payload) != expected:
        raise ValueError(
            f"invalid LDM matrix chunk length: expected {expected}, got {len(payload)}"
        )
    return n, nnz


def _unpack_chunk(payload: bytes) -> tuple[sps.csr_matrix, np.ndarray]:
    n, nnz = _chunk_shape(payload)
    cursor = _CHUNK.size
    indptr = np.frombuffer(payload, _I4, n + 1, cursor)
    cursor += (n + 1) * 4
    indices = np.frombuffer(payload, _I4, nnz, cursor)
    cursor += nnz * 4
    data = np.frombuffer(payload, _F8, nnz, cursor)
    cursor += nnz * 8
    vector = np.frombuffer(payload, _F8, n, cursor)
    if indptr[0] != 0 or indptr[-1] != nnz or np.any(indptr[1:] < indptr[:-1]):
        raise ValueError("invalid CSR row offsets in LDM matrix chunk")
    if np.any(indices < 0) or np.any(indices >= n):
        raise ValueError("invalid CSR column index in LDM matrix chunk")
    return sps.csr_matrix((data, indices, indptr), shape=(n, n)), vector


def _offsets(counts: np.ndarray) -> np.ndarray:
    return np.concatenate(([0], np.cumsum(counts))).astype(np.int64)


def _aligned_ldm(matrix: sps.csr_matrix, vector: np.ndarray, located) -> LDM:
    """A stored block aligned to requested variants: row ``located[i]`` of the
    block, or an identity row and column where it is -1 (off the panel)."""
    located = np.asarray(located, dtype=np.intp)
    usable = located >= 0
    rows = located[usable]
    if rows.size == 0:
        return LDM.identity(len(located))
    out_positions = np.flatnonzero(usable)
    selected = matrix[rows, :][:, rows].tocoo()
    off_panel = np.flatnonzero(~usable)
    full = sps.csr_matrix(
        (
            np.concatenate((np.ones(off_panel.size), selected.data)),
            (
                np.concatenate((off_panel, out_positions[selected.row])),
                np.concatenate((off_panel, out_positions[selected.col])),
            ),
        ),
        shape=(len(located), len(located)),
    )
    full_vector = np.zeros(len(located))
    full_vector[out_positions] = vector[rows]
    return LDM(full, full_vector, n_covered=rows.size)


# Messages for the compiled block checks' error codes.
_BLOCK_ERRORS = {
    1: "invalid CSR row offsets in LDM matrix chunk",
    2: "invalid CSR column index in LDM matrix chunk",
    3: "LDM matrix contains non-finite values for {gene!r}",
    4: "LDM matrix chunk for {gene!r} needs sorted, distinct, mirrored indices",
}


@dataclass(frozen=True)
class PanelBlocks:
    """A panel's stored blocks, concatenated, and where a Dataset reads them.

    Block ``b`` owns rows ``row_offset[b]:row_offset[b + 1]`` of ``mean``,
    CSR offsets from ``indptr_offset[b]`` and entries from ``nnz_offset[b]``.
    Dataset gene ``g`` reads block ``block[g]``, none when it is -1, and
    ``located`` gives each dataset variant's row in its gene's block, or -1
    off the panel.
    """

    located: np.ndarray
    block: np.ndarray
    row_offset: np.ndarray
    indptr_offset: np.ndarray
    nnz_offset: np.ndarray
    indptr: np.ndarray
    indices: np.ndarray
    data: np.ndarray
    mean: np.ndarray

    @classmethod
    def identity(cls, n_genes: int, n_variants: int) -> PanelBlocks:
        offset = np.zeros(1, dtype=np.int64)
        return cls(
            located=np.full(n_variants, -1, dtype=np.int32),
            block=np.full(n_genes, -1, dtype=np.int32),
            row_offset=offset,
            indptr_offset=offset,
            nnz_offset=offset,
            indptr=np.zeros(0, dtype=np.int32),
            indices=np.zeros(0, dtype=np.int32),
            data=np.zeros(0),
            mean=np.zeros(0),
        )

    def ldm(self, gene: int, rows: slice) -> LDM:
        """Dataset gene ``gene``'s LD, whose variants are dataset rows ``rows``.

        The same matrix as :meth:`LDMLoader.load_gene_ldm`, read from these
        arrays instead of the panel file.
        """
        n = rows.stop - rows.start
        block = int(self.block[gene])
        if block < 0:
            return LDM.identity(n)
        first, last = self.row_offset[block], self.row_offset[block + 1]
        size = int(last - first)
        start = self.indptr_offset[block]
        indptr = self.indptr[start : start + size + 1]
        entries = slice(self.nnz_offset[block], self.nnz_offset[block] + indptr[-1])
        matrix = sps.csr_matrix(
            (self.data[entries], self.indices[entries], indptr), shape=(size, size)
        )
        return _aligned_ldm(matrix, self.mean[first:last], self.located[rows])

    def scaled_ldms(self, genes, rows, scale: np.ndarray):
        """Yield each gene's LD scaled to ``D R D``, aligned in compiled passes.

        ``genes`` are dataset gene numbers, ``rows`` their row slices, and
        ``scale`` the diagonal ``d`` over every dataset row. Gene by gene these
        are exactly ``self.ldm(gene, rows).scale(scale[rows])``; a pass aligns
        at most ``_ALIGN_ENTRIES`` entries, so memory stays bounded.
        """
        from kasm import _core

        genes = np.asarray(genes, dtype=np.intp)
        starts = np.asarray([r.start for r in rows], dtype=np.int64)
        sizes = np.asarray([r.stop - r.start for r in rows], dtype=np.int64)
        ends = np.cumsum(sizes)
        # A gene has at most its block's stored entries and one per variant
        # off the panel.
        block = self.block[genes]
        on_panel = block >= 0
        entries = sizes.copy()
        entries[on_panel] += np.diff(self.nnz_offset)[block[on_panel]]
        entry_ends = np.cumsum(entries)
        first = 0
        while first < len(genes):
            done = int(ends[first - 1]) if first else 0
            spent = int(entry_ends[first - 1]) if first else 0
            last = max(
                first + 1,
                int(np.searchsorted(entry_ends, spent + _ALIGN_ENTRIES, "right")),
            )
            offset = np.concatenate(([0], ends[first:last] - done))
            take = np.repeat(starts[first:last] - offset[:-1], sizes[first:last])
            take += np.arange(offset[-1])
            located = self.located[take]
            indptr, indices, data, mean = _core.aligned_ld(
                {
                    "located": located,
                    "scale": np.ascontiguousarray(scale[take], dtype=float),
                    "block": block[first:last],
                    "gene_offset": offset,
                    "row_offset": self.row_offset,
                    "indptr_offset": self.indptr_offset,
                    "nnz_offset": self.nnz_offset,
                    "indptr": self.indptr,
                    "indices": self.indices,
                    "data": self.data,
                    "mean": self.mean,
                }
            )
            for begin, end in zip(offset[:-1].tolist(), offset[1:].tolist()):
                lo, hi = int(indptr[begin]), int(indptr[end])
                n = end - begin
                # A gene's own offsets fit int32, which spares SciPy a scan
                # of their range.
                yield LDM(
                    sps.csr_matrix(
                        (
                            data[lo:hi],
                            indices[lo:hi] - begin,
                            (indptr[begin : end + 1] - lo).astype(np.int32),
                        ),
                        shape=(n, n),
                    ),
                    mean[begin:end],
                    n_covered=int(np.count_nonzero(located[begin:end] >= 0)),
                )
            first = last

    def dense(self, gene: int, rows: slice) -> np.ndarray:
        """The same LD as :meth:`ldm`, as a dense symmetric array."""
        from kasm import _core

        n = rows.stop - rows.start
        out = np.empty((n, n))
        _core.dense_ldm(
            dict(
                located=self.located[rows],
                scale=np.ones(n),
                block=self.block[gene : gene + 1],
                row_offset=self.row_offset,
                indptr_offset=self.indptr_offset,
                nnz_offset=self.nnz_offset,
                indptr=self.indptr,
                indices=self.indices,
                data=self.data,
                mean=self.mean,
            ),
            out,
        )
        return out


@dataclass(frozen=True)
class _PanelIndex:
    """A panel's gene and variant metadata and its member table."""

    gene_names: tuple[str, ...]
    gene_position: dict[str, int]
    byte_offsets: np.ndarray
    variant_bytes: bytes
    members: dict[str, ZipInfo]


@functools.lru_cache(maxsize=1)
def _panel_index(path: str, version: tuple[int, ...]) -> _PanelIndex:
    """Read a panel's metadata once; the most recent panel stays cached.

    Every Dataset on one panel opens its own loader, and the metadata is the
    costly part of opening. ``version`` holds the file's inode, size and
    change times, so a rewritten panel is read again.
    """
    with ZipFile(path) as archive:
        gene_names = tuple(archive.read("meta/genes.txt").decode().splitlines())
        if len(set(gene_names)) != len(gene_names):
            raise ValueError("LDM metadata contains duplicate gene names")
        byte_offsets = np.frombuffer(
            archive.read("meta/gene_byte_offsets.i8"), dtype="<i8"
        )
        variant_bytes = archive.read("meta/variant_ids.txt")
        members = {info.filename: info for info in archive.infolist()}
    if len(byte_offsets) != len(gene_names) + 1:
        raise ValueError("LDM metadata offset counts do not match its genes")
    if (
        byte_offsets[0] != 0
        or np.any(byte_offsets[1:] < byte_offsets[:-1])
        or byte_offsets[-1] != len(variant_bytes)
    ):
        raise ValueError("LDM metadata contains invalid offsets")
    return _PanelIndex(
        gene_names=gene_names,
        gene_position={gene: position for position, gene in enumerate(gene_names)},
        byte_offsets=byte_offsets,
        variant_bytes=variant_bytes,
        members=members,
    )


def _read_member(archive: mmap.mmap, members: dict[str, ZipInfo], name: str) -> bytes:
    """A member's decompressed, CRC-checked payload from a mapped archive."""
    info = members[name]
    header = _LOCAL_HEADER.unpack_from(archive, info.header_offset)
    if header[0] != b"PK\x03\x04":
        raise BadZipFile(f"bad local file header for {name!r}")
    start = info.header_offset + _LOCAL_HEADER.size + header[-2] + header[-1]
    raw = archive[start : start + info.compress_size]
    if info.compress_type == ZIP_STORED:
        payload = raw
    elif info.compress_type == ZIP_DEFLATED:
        payload = zlib.decompress(raw, -15, info.file_size)
    else:
        raise BadZipFile(f"unsupported compression for {name!r}")
    if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
        raise BadZipFile(f"bad CRC-32 for {name!r}")
    return payload


@dataclass(frozen=True)
class _StoredBlocks:
    """Blocks of a list of a panel's genes, unpacked in the list's order.

    The arrays are those of :class:`PanelBlocks`, read-only, with block ``b``
    the list's gene ``b``. ``failure`` holds, for each block that cannot be
    read, the error's type and arguments, raised when a Dataset uses it.
    """

    row_offset: np.ndarray
    indptr_offset: np.ndarray
    nnz_offset: np.ndarray
    indptr: np.ndarray
    indices: np.ndarray
    data: np.ndarray
    mean: np.ndarray
    failure: dict[int, tuple[type[Exception], tuple]]


# The whole panel most recently unpacked, which every Dataset on it shares.
_WHOLE_PANEL: dict[tuple, _StoredBlocks] = {}
# A Dataset on fewer than this share of its panel's genes unpacks only their
# blocks rather than the whole panel.
_OWN_BLOCKS_SHARE = 1 / 16


def _stored_blocks(path: str, version: tuple[int, ...]) -> _StoredBlocks:
    """Every block of a panel, unpacked once per process for its Datasets.

    Only the most recent panel stays cached, and it is let go before another
    is unpacked, so the cache never holds two.
    """
    key = (path, version)
    if key not in _WHOLE_PANEL:
        _WHOLE_PANEL.clear()
        genes = range(len(_panel_index(path, version).gene_names))
        _WHOLE_PANEL[key] = _unpack_blocks(path, version, genes)
    return _WHOLE_PANEL[key]


def _unpack_blocks(path: str, version: tuple[int, ...], positions) -> _StoredBlocks:
    """Decompress and check the blocks of the panel's genes at ``positions``.

    Block ``b`` of the result is the panel's gene ``positions[b]``.
    """
    from kasm import _core

    index = _panel_index(path, version)
    n_blocks = len(positions)
    rows = np.zeros(n_blocks, dtype=np.int64)
    nnz = np.zeros(n_blocks, dtype=np.int64)
    payloads, readable, failure = [], [], {}
    with open(path, "rb") as file:
        stat = os.fstat(file.fileno())
        if (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != version:
            raise ValueError(f"LD panel {path} changed while in use")
        archive = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
    with archive:
        for at, position in enumerate(positions):
            gene = index.gene_names[position]
            try:
                payload = _read_member(archive, index.members, f"matrix/{gene}.bin")
                rows[at], nnz[at] = _chunk_shape(payload)
            except (BadZipFile, KeyError, ValueError, zlib.error) as error:
                failure[at] = (type(error), error.args)
                continue
            payloads.append(payload)
            readable.append(at)
    # A block that cannot be read keeps one CSR offset and no rows.
    row_offset = _offsets(rows)
    indptr_offset = _offsets(rows + 1)
    nnz_offset = _offsets(nnz)
    indptr = np.zeros(indptr_offset[-1], dtype=np.int32)
    indices = np.empty(nnz_offset[-1], dtype=np.int32)
    data = np.empty(nnz_offset[-1])
    mean = np.empty(row_offset[-1])
    readable = np.asarray(readable, dtype=np.intp)
    error = np.empty(len(readable), dtype=np.int32)
    _core.unpack_panel_blocks(
        payloads,
        rows[readable],
        nnz[readable],
        row_offset[readable],
        indptr_offset[readable],
        nnz_offset[readable],
        indptr,
        indices,
        data,
        mean,
        error,
    )
    for at in np.flatnonzero(error):
        block = int(readable[at])
        gene = index.gene_names[positions[block]]
        failure[block] = (
            ValueError,
            (_BLOCK_ERRORS[int(error[at])].format(gene=gene),),
        )
    arrays = (row_offset, indptr_offset, nnz_offset, indptr, indices, data, mean)
    for array in arrays:
        array.setflags(write=False)
    return _StoredBlocks(*arrays, failure=failure)


class LDMLoader:
    """Load a compact correlation panel and align each gene to a Dataset."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if self.path.suffix != ".ldm" or not self.path.is_file():
            raise ValueError(f"LD panel must be a .ldm file, got {self.path}")
        stat = self.path.stat()
        # Keys the process-wide caches of this panel's metadata and blocks.
        self._key = (
            str(self.path.resolve()),
            (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns),
        )
        index = _panel_index(*self._key)
        self._gene_names = index.gene_names
        self._gene_position = index.gene_position
        self._byte_offsets = index.byte_offsets
        self._variant_bytes = index.variant_bytes
        self._members = index.members
        # Held for member reads and released by close().
        self._file = open(self.path, "rb")  # noqa: SIM115

    @property
    def genes(self) -> set[str]:
        return set(self._gene_names)

    def _ids(self, gene: str) -> list[str]:
        try:
            position = self._gene_position[gene]
        except KeyError:
            raise KeyError(
                f"gene {gene!r} is not in the LD panel at {self.path}"
            ) from None
        start, stop = map(int, self._byte_offsets[position : position + 2])
        if start == stop:
            return []
        return self._variant_bytes[start:stop].decode().splitlines()

    def load_gene_ldm(self, gene: str, variant_ids, *, _canonical: bool = False) -> LDM:
        requested = (
            np.asarray(variant_ids, dtype=object)
            if _canonical
            else _variant_id_array(variant_ids)
        )
        if len(set(requested)) != len(requested):
            raise ValueError(
                f"duplicate variant IDs requested for {gene!r}; LD would be structurally singular"
            )
        panel_ids = self._ids(gene)
        with mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ) as archive:
            payload = _read_member(archive, self._members, f"matrix/{gene}.bin")
        matrix, vector = _unpack_chunk(payload)
        if matrix.shape[0] != len(panel_ids):
            raise ValueError(f"LDM metadata and matrix disagree for {gene!r}")
        if not np.isfinite(matrix.data).all() or not np.isfinite(vector).all():
            raise ValueError(f"LDM matrix contains non-finite values for {gene!r}")
        positions = {variant: i for i, variant in enumerate(panel_ids)}
        located = np.fromiter(
            (positions.get(variant, -1) for variant in requested),
            dtype=np.intp,
            count=len(requested),
        )
        return _aligned_ldm(matrix, vector, located)

    def _load_blocks(
        self, genes, variant_ids: pl.Series, gene_offset: np.ndarray
    ) -> PanelBlocks:
        """Align every gene's block at once; genes not in the panel get none.

        ``variant_ids`` are a Dataset's distinct canonical IDs in gene-major
        order, with gene ``g`` at rows ``gene_offset[g]:gene_offset[g + 1]``.
        The result matches :meth:`load_gene_ldm` gene by gene.
        """
        from kasm import _core

        genes = list(genes)
        block = np.asarray(
            [self._gene_position.get(gene, -1) for gene in genes], dtype=np.int32
        )
        present = np.flatnonzero(block >= 0)
        begin = np.zeros(len(genes), dtype=np.int64)
        end = np.zeros(len(genes), dtype=np.int64)
        begin[present] = self._byte_offsets[block[present]]
        end[present] = self._byte_offsets[block[present] + 1]
        n_ids = np.empty(len(genes), dtype=np.int64)
        located = np.empty(len(variant_ids), dtype=np.int32)
        _core.match_panel_ids(
            self._variant_bytes,
            begin,
            end,
            variant_ids,
            np.asarray(gene_offset, dtype=np.int64),
            n_ids,
            located,
        )
        if len(present) < _OWN_BLOCKS_SHARE * len(self._gene_names):
            stored = _unpack_blocks(*self._key, block[present].tolist())
            block[present] = np.arange(len(present), dtype=np.int32)
        else:
            stored = _stored_blocks(*self._key)
        if stored.failure:
            for g in present:
                if int(block[g]) in stored.failure:
                    kind, args = stored.failure[int(block[g])]
                    raise kind(*args)
        rows = np.diff(stored.row_offset)[block[present]]
        disagree = present[rows != n_ids[present]]
        if disagree.size:
            raise ValueError(
                f"LDM metadata and matrix disagree for {genes[disagree[0]]!r}"
            )
        return PanelBlocks(
            located=located,
            block=block,
            row_offset=stored.row_offset,
            indptr_offset=stored.indptr_offset,
            nnz_offset=stored.nnz_offset,
            indptr=stored.indptr,
            indices=stored.indices,
            data=stored.data,
            mean=stored.mean,
        )

    def close(self) -> None:
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __contains__(self, gene: str) -> bool:
        return gene in self._gene_position


# ---------------------------------------------------------------------------
# Pseudo-inverse quadratic forms of every gene's LD
# ---------------------------------------------------------------------------

_EPS = np.finfo(float).eps


def _block_eigen(sparse: sps.csr_matrix, vectors):
    """Eigenvalues of a symmetric sparse matrix and vectors rotated into its
    eigenbasis, one connected block at a time.

    Eigenpair ``k`` of a block is stored at the block's ``k``-th row, so every
    position stays inside its block.
    """
    n = sparse.shape[0]
    _, labels = connected_components(sparse, directed=False)
    sizes = np.bincount(labels)
    eigenvalues = sparse.diagonal().astype(float)
    rotated = [np.array(vector, dtype=float) for vector in vectors]
    if sizes.max(initial=1) == 1:
        return eigenvalues, rotated
    order = np.argsort(labels, kind="stable")
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    position = np.empty(n, dtype=np.intp)
    position[order] = np.arange(n) - np.repeat(starts, sizes)
    entries = sparse.tocoo()
    entry_size = sizes[labels[entries.row]]
    # The blocks of more than one row and their entries, each grouped by
    # size in their own order, so that each size reads only its own.
    blocks_by_size = np.flatnonzero(sizes > 1)
    blocks_by_size = blocks_by_size[np.argsort(sizes[blocks_by_size], kind="stable")]
    block_sizes, first_block = np.unique(sizes[blocks_by_size], return_index=True)
    block_bounds = np.append(first_block, len(blocks_by_size))
    entries_by_size = np.flatnonzero(entry_size > 1)
    entries_by_size = entries_by_size[
        np.argsort(entry_size[entries_by_size], kind="stable")
    ]
    entry_bounds = np.searchsorted(
        entry_size[entries_by_size], np.append(block_sizes, sizes.max() + 1)
    )
    # A block's slot among the blocks of its size.
    slot = np.empty(len(sizes), dtype=np.intp)
    for k, size in enumerate(block_sizes):
        blocks = blocks_by_size[block_bounds[k] : block_bounds[k + 1]]
        slot[blocks] = np.arange(len(blocks))
        chosen = entries_by_size[entry_bounds[k] : entry_bounds[k + 1]]
        rows, cols = entries.row[chosen], entries.col[chosen]
        dense = np.zeros((len(blocks), size, size))
        dense[slot[labels[rows]], position[rows], position[cols]] = entries.data[chosen]
        values, basis = np.linalg.eigh(dense)
        members = order[starts[blocks][:, None] + np.arange(size)]
        eigenvalues[members] = values
        for out, vector in zip(rotated, vectors):
            out[members] = np.einsum("bik,bi->bk", basis, vector[members])
    return eigenvalues, rotated


def _dense_pinv_quadform(covariance, vector, rtol):
    """``vector' R+ vector`` and the retained rank from a dense eigensolve.

    LAPACK's QR driver defines the reference answer; the default MRRR driver
    can fail on near-singular LD.
    """
    values, basis = eigh(
        (covariance + covariance.T) / 2, driver="ev", check_finite=False
    )
    scale = np.max(np.abs(values), initial=0.0)
    support = np.abs(values) > scale * rtol
    if np.any(values[support] < 0):
        raise np.linalg.LinAlgError("LD has negative supported eigenvalues")
    projected = vector @ basis[:, support]
    return max(float(np.sum(projected**2 / values[support])), 0.0), int(support.sum())


# A gene with a connected LD block above this size is solved from a sparse
# factorization; the eigendecomposition of the block costs its size cubed.
_LARGE_BLOCK = 256


def _shifted_solver(sparse, mean, shift):
    """Solve with ``R - shift I`` for ``R = S - m m'``, and count its negative
    eigenvalues (Sylvester inertia), or None when the factorization of the
    sparse part pivoted off its diagonal."""
    n = len(mean)
    factor = splu(
        (sparse - shift * sps.identity(n)).tocsc(),
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    if not np.array_equal(factor.perm_r, factor.perm_c):
        return None
    direction = factor.solve(mean)
    schur = 1.0 - mean @ direction

    def solve(values):
        partial = factor.solve(values)
        return partial + np.multiply.outer(direction, mean @ partial / schur)

    return solve, int((factor.U.diagonal() < 0).sum()) + int(schur < 0)


def _sparse_pinv_quadform(sparse, mean, vector, rtol):
    """``vector' R+ vector`` and the retained rank for one gene's sparse
    ``R = S - m m'``, or None when they are not settled to rounding error.

    The dropped eigenvalues are counted by inertia at the cut and their
    eigenvectors found by inverse iteration; the solve on their complement is
    refined until its residual no longer changes the quadratic form.
    """
    n = len(mean)

    def apply(values):
        return sparse @ values - np.multiply.outer(mean, mean @ values)

    rng = np.random.default_rng(0)
    largest = abs(
        eigsh(
            LinearOperator((n, n), matvec=apply, dtype=float),
            k=1,
            v0=rng.standard_normal(n),
            return_eigenvectors=False,
        )[0]
    )
    cut = rtol * largest
    solvers = [_shifted_solver(sparse, mean, shift) for shift in (-cut, cut, -cut / 8)]
    if None in solvers:
        return None
    (_, negative), (_, dropped), (solve, _) = solvers
    if negative:
        raise np.linalg.LinAlgError("LD has negative supported eigenvalues")
    null = np.zeros((n, 0))
    if dropped:
        basis = rng.standard_normal((n, min(dropped + 8, n)))
        for _ in range(60):
            basis = np.linalg.qr(solve(basis))[0]
            image = apply(basis)
            ritz, rotation = np.linalg.eigh(basis.T @ image)
            null = basis @ rotation[:, :dropped]
            error = image @ rotation[:, :dropped] - null * ritz[:dropped]
            if np.abs(error).max() <= 4 * _EPS * largest:
                break
        else:
            return None
        if ritz[dropped - 1] > cut:
            return None
    target = vector - null @ (null.T @ vector)
    solution, residual = np.zeros(n), target
    for _ in range(30):
        step = solve(residual)
        solution += step - null @ (null.T @ step)
        residual = target - apply(solution)
        value, correction = solution @ target, solution @ residual
        if abs(correction) <= 1e-13 * value:
            return float(value + correction), n - dropped
    return None


def _pinv_quadforms(sparse, mean, vector, gene_offset, rtol):
    """Per gene, ``vector' R+ vector`` and the rank of ``R+`` for the gene
    blocks of ``R = S - m m'``, dropping eigenvalues ``|l| <= rtol max|l|``;
    also how many genes needed the secular equation and a dense eigensolve.

    Genes with a large connected block are solved from a sparse factorization
    of ``S``, the rest from the eigenbasis of their blocks.
    """
    sparse = sps.csr_matrix((sparse + sparse.T) / 2)
    n_genes = len(gene_offset) - 1
    gene_of = np.repeat(np.arange(n_genes), np.diff(gene_offset))
    _, labels = connected_components(sparse, directed=False)
    block_size = np.bincount(labels)[labels]
    value, rank = np.zeros(n_genes), np.zeros(n_genes, dtype=np.int64)
    solved = np.zeros(n_genes, dtype=bool)
    for gene in np.unique(gene_of[block_size > _LARGE_BLOCK]):
        rows = slice(gene_offset[gene], gene_offset[gene + 1])
        result = _sparse_pinv_quadform(
            sparse[rows, rows], mean[rows], vector[rows], rtol
        )
        if result is not None:
            value[gene], rank[gene] = result
            solved[gene] = True
    rest = np.flatnonzero(~solved)
    if not rest.size:
        return value, rank, 0, 0
    rows = np.flatnonzero(~solved[gene_of])
    value[rest], rank[rest], n_secular, n_dense = _block_pinv_quadforms(
        sparse[rows][:, rows],
        mean[rows],
        vector[rows],
        np.append(0, np.cumsum(np.diff(gene_offset)[rest])),
        rtol,
    )
    return value, rank, n_secular, n_dense


def _block_pinv_quadforms(sparse, mean, vector, gene_offset, rtol):
    """``_pinv_quadforms`` from the eigenbasis of ``S``'s connected blocks.

    This is exactly the dense eigendecomposition's answer without forming
    ``R``. In the eigenbasis of ``S``'s small connected blocks, a gene's ``R``
    is ``diag(d) - z z'``. Directions where ``z`` vanishes keep their
    eigenvalue ``d``; on the rest, Sylvester inertia of the secular function
    ``1 - sum z^2 / (d - s)`` counts the eigenvalues above the cut, and when
    every one clears it the quadratic form is a Sherman-Morrison solve. The
    other genes, such as those where ``S`` is singular along ``m``, are solved
    from every root of the secular equation in compiled code, and densely
    only if LAPACK's root finder fails.
    """
    sizes = np.diff(gene_offset)
    starts = gene_offset[:-1]
    gene_of = np.repeat(np.arange(len(sizes)), sizes)
    d, (z, c) = _block_eigen(sparse, (mean, vector))
    z2 = z * z
    rho = np.add.reduceat(z2, starts)
    # The largest eigenvalue lies between max(second d, d_top - z_top^2) and
    # d_top, so the cut does too.
    high = np.maximum.reduceat(d, starts)
    top = np.maximum.reduceat(
        np.where(d == high[gene_of], np.arange(len(d)), -1), starts
    )
    others = d.copy()
    others[top] = -np.inf
    second = np.maximum.reduceat(others, starts)
    low = np.maximum(second, high - z2[top])
    cut_high, cut_low = (rtol * high)[gene_of], (rtol * low)[gene_of]
    largest = np.maximum(np.maximum.reduceat(np.abs(d), starts), rho)
    negligible = np.sqrt(rho)[gene_of] * np.abs(z) <= (8 * _EPS * largest)[gene_of]
    dropped = negligible & (np.abs(d) <= cut_high)
    unsure = dropped != (negligible & (np.abs(d) <= cut_low))
    keep = ~dropped
    retained = np.add.reduceat(keep.astype(np.int64), starts)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        kept_z2 = np.where(keep, z2, 0.0)
        above = np.add.reduceat((keep & (d > cut_high)).astype(np.int64), starts)
        secular = 1.0 - np.add.reduceat(
            kept_z2 / np.where(keep, d - cut_high, 1.0), starts
        )
        exact = (
            (high > 0)
            & ~np.logical_or.reduceat(unsure, starts)
            & (above + (secular > 0) - 1 == retained)
        )
        kept_d = np.where(keep, d, 1.0)
        kept_c = np.where(keep, c, 0.0)
        gamma = 1.0 - np.add.reduceat(kept_z2 / kept_d, starts)
        coupling = np.add.reduceat(np.where(keep, z, 0.0) * kept_c / kept_d, starts)
        value = np.add.reduceat(kept_c * kept_c / kept_d, starts) + coupling**2 / gamma
    value = np.maximum(value, 0.0)
    rank = retained.copy()
    from kasm import _core

    secular = np.flatnonzero(~exact)
    value[secular], rank[secular], status = _core.rank_one_pinv_quadforms(
        d, z, c, np.asarray(gene_offset, dtype=np.int64), secular, rtol
    )
    if np.any(status == 1):
        raise np.linalg.LinAlgError("LD has negative supported eigenvalues")
    dense = secular[status == 2]
    for gene in dense:
        rows = slice(gene_offset[gene], gene_offset[gene + 1])
        covariance = sparse[rows, rows].toarray() - np.outer(mean[rows], mean[rows])
        value[gene], rank[gene] = _dense_pinv_quadform(covariance, vector[rows], rtol)
    return value, rank, len(secular), len(dense)
