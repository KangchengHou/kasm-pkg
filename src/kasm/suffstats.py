"""Base sufficient statistics: the LD-dependent work, done once.

Every estimator in the package is a linear-in-moments fit against the same five
per-gene quantities, so they are computed once, stored, and reused. For kernels
``K_i`` and the scaled LD ``R_s = D R D``:

``trace[g, i]``
    ``tr(K_i R_s)``
``quadform[g, i]``
    ``b' K_i b`` for ``b = beta / (se^2 N)``
``pair_trace[g, i, j]``
    ``tr(K_i R_s K_j R_s)`` — the Gram matrix of the moment system
``burden_cov[g, p, q]``
    ``u_p' R_s u_q``, from which every burden and cross entry above follows
``burden_beta[g, p]``
    ``u_p' b``

Symmetric statistics are packed upper triangles, and every array is gene-major
so one gene's block is contiguous.

``compute_suffstats`` gathers NumPy arrays from ``Model`` and hands every gene
to the compiled sweep in ``src/cpp/sweep.cpp``; the arithmetic never sees
``Model``.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property

import numpy as np

from kasm import _core
from kasm._logging import logger
from kasm.kernels import KernelLayout

# ---------------------------------------------------------------------------
# Packed symmetric storage
# ---------------------------------------------------------------------------


def packed_size(n: int) -> int:
    """Length of a packed upper triangle, diagonal included."""
    return n * (n + 1) // 2


def pack_symmetric(matrix: np.ndarray) -> np.ndarray:
    """Upper triangle of a symmetric matrix, row-major."""
    rows, cols = np.triu_indices(matrix.shape[0])
    return matrix[rows, cols]


def unpack_symmetric(packed: np.ndarray, n: int) -> np.ndarray:
    """Rebuild a symmetric matrix from its packed upper triangle.

    Accepts a single packed vector or a stack of them, in which case the
    leading axis is preserved and the matrix axes come last.
    """
    rows, cols = np.triu_indices(n)
    out = np.zeros(packed.shape[:-1] + (n, n))
    out[..., rows, cols] = packed
    out[..., cols, rows] = packed
    return out


def _packed_positions(rows: np.ndarray, cols: np.ndarray, n: int) -> np.ndarray:
    """Positions of upper-triangle coordinates in row-major packed storage."""
    rows, cols = np.minimum(rows, cols), np.maximum(rows, cols)
    return rows * n - rows * (rows - 1) // 2 + cols - rows


def _extend_packed(
    base: np.ndarray,
    extension_rows: np.ndarray,
    old: np.ndarray,
    new: np.ndarray,
    n: int,
) -> np.ndarray:
    """Scatter a packed old/old block and dense new rows into packed arrays."""
    result = np.zeros(
        (base.shape[0], packed_size(n)), dtype=np.result_type(base, extension_rows)
    )
    base_rows, base_cols = np.triu_indices(len(old))
    result[:, _packed_positions(old[base_rows], old[base_cols], n)] = base

    # Every new/old pair is unique. For new/new pairs retain only the row whose
    # extended index is the upper-triangle row, avoiding duplicate assignment.
    columns = np.arange(n)
    is_new = np.zeros(n, dtype=bool)
    is_new[new] = True
    rows = np.repeat(new, n)
    row_positions = np.repeat(np.arange(len(new)), n)
    columns = np.tile(columns, len(new))
    keep = ~is_new[columns] | (columns >= rows)
    result[:, _packed_positions(rows[keep], columns[keep], n)] = extension_rows[
        :, row_positions[keep], columns[keep]
    ]
    return result


def _extended_gram(base, layout, added, rows=slice(None)):
    """Per-gene burden grams over an extension's burden columns.

    ``added`` holds the added burden columns' rows of the gram.
    """
    old, new = _burden_positions(base.burden_labels, layout.burden_labels)
    n_burden = layout.n_burden
    base_gram = unpack_symmetric(base.burden_cov_upper[rows], len(old))
    gram = np.empty((len(base_gram), n_burden, n_burden))
    gram[:, old[:, None], old] = base_gram
    added = added[rows]
    gram[:, new, :] = added
    gram[:, :, new] = added.transpose(0, 2, 1)
    return gram


def _burden_positions(base_labels, extended_labels):
    old = np.asarray(
        [extended_labels.index(label) for label in base_labels], dtype=np.intp
    )
    return old, np.setdiff1d(np.arange(len(extended_labels)), old)


def _low_rank_factors(layout):
    """Burden positions and multiplier of each burden or cross kernel."""
    index = KernelIndex.from_layout(layout)
    kernels = np.r_[index.burden_indices, index.cross_indices]
    left = np.r_[np.arange(len(index.burden_indices)), index.cross_left]
    right = np.r_[np.arange(len(index.burden_indices)), index.cross_right]
    multiplier = np.r_[
        np.ones(len(index.burden_indices)), np.full(len(index.cross_indices), 2.0)
    ]
    return kernels, left, right, multiplier


_PAIR_CHUNK = 1024


def _fill_burden_pair_rows(base, layout, new_indices, added, pair):
    """Write a burden extension's burden and cross pair columns from grams.

    Without within-gene groups, kernel ``(p, q)`` with multiplier ``c`` is
    ``c sym(u_p u_q')``, so a burden or cross pair is
    ``c1 c2 / 2 (G_p1p2 G_q1q2 + G_p1q2 G_q1p2)`` for the burden gram ``G``.
    The LD sweep therefore computes only the diagonal-kernel columns.
    """
    kernels, left, right, multiplier = _low_rank_factors(layout)
    position = {kernel: i for i, kernel in enumerate(kernels)}
    rows_of = [position[kernel] for kernel in new_indices]
    p1, q1, c1 = left[rows_of], right[rows_of], multiplier[rows_of]
    scale = c1[:, None] * multiplier / 2
    for start in range(0, len(pair), _PAIR_CHUNK):
        rows = slice(start, start + _PAIR_CHUNK)
        gram = _extended_gram(base, layout, added, rows)
        products = gram[:, p1[:, None], left] * gram[:, q1[:, None], right] + (
            gram[:, p1[:, None], right] * gram[:, q1[:, None], left]
        )
        pair[rows, :, kernels] = scale * products


def _aggregate_pair_rows(base, extension, kept, weights, blocks, n_blocks):
    """Block sums of burden and cross pair rows from grams.

    ``weights`` holds one column per channel for the kept genes. Every burden
    or cross product has a factor ``G_ab`` with ``a`` an added burden column,
    so each block needs only the weighted cross moments of those added rows
    with the whole gram, whose symmetry halves the columns. Genes with zero
    weight in a channel are skipped, which for binary gene annotations visits
    each gene in two channels rather than all of them.
    """
    layout = extension.layout
    kernels, left, right, multiplier = _low_rank_factors(layout)
    position = {kernel: i for i, kernel in enumerate(kernels)}
    added = [position[kernel] for kernel in extension.new_indices]
    p1, q1, c1 = left[added], right[added], multiplier[added]
    old, new = _burden_positions(base.burden_labels, layout.burden_labels)
    rank = np.full(layout.n_burden, -1)
    rank[new] = np.arange(len(new))
    if np.any((rank[p1] < 0) & (rank[q1] < 0)):
        raise ValueError("an added kernel must use an added burden column")
    n_burden = layout.n_burden
    # The kept genes in block order, each block a run of rows in gene order,
    # and the whole gram's packed columns as the base gram's then the added
    # rows' with every column, added pairs once.
    order = np.argsort(blocks, kind="stable")
    bounds = np.searchsorted(blocks[order], np.arange(n_blocks + 1))
    genes = np.flatnonzero(kept)[order]
    added_grams = extension.payload.burden_cov[genes]
    added_rows = added_grams.reshape(len(genes), -1)
    base_rows = base.burden_cov_upper[genes]
    row, column = (
        np.repeat(np.arange(len(new)), n_burden),
        np.tile(np.arange(n_burden), len(new)),
    )
    once = (rank[column] < 0) | (column >= new[row])
    new_rows = added_grams[:, row[once], column[once]]
    base_row, base_column = np.triu_indices(len(old))
    columns = np.empty(packed_size(n_burden), dtype=np.intp)
    columns[
        np.r_[
            _packed_positions(old[base_row], old[base_column], n_burden),
            _packed_positions(new[row[once]], column[once], n_burden),
        ]
    ] = np.arange(len(columns))

    def entry(a, b, c, d):
        # Where sum_g w_g G_ab G_cd, with a or c an added column, is among a
        # block's moments of the added rows with the whole gram.
        swap = rank[a] < 0
        first, second = np.where(swap, c, a), np.where(swap, a, c)
        firsts, seconds = np.where(swap, d, b), np.where(swap, b, d)
        return (rank[first] * n_burden + firsts) * len(columns) + columns[
            _packed_positions(second, seconds, n_burden)
        ]

    shape = (len(added), len(kernels))
    p1, q1 = np.broadcast_to(p1[:, None], shape), np.broadcast_to(q1[:, None], shape)
    p2, q2 = np.broadcast_to(left, shape), np.broadcast_to(right, shape)
    straight, crossed = entry(p1, p2, q1, q2), entry(p1, q2, q1, p2)
    scale = (c1[:, None] * multiplier / 2)[:, :, None]
    n_channels = weights.shape[1]
    weights = weights[order]
    nonzero = weights != 0
    unit = bool(np.all(weights[nonzero] == 1.0))
    # One block's moments at a time, channels last as in the pair rows.
    moments = np.empty((added_rows.shape[1], len(columns), n_channels))
    flat = moments.reshape(-1, n_channels)
    low, other = np.empty((2, *shape, n_channels))
    split = base_rows.shape[1]
    pair = np.zeros((n_blocks, len(added), layout.n_kernels, n_channels))
    for block in range(n_blocks):
        start, stop = bounds[block], bounds[block + 1]
        moments.fill(0.0)
        for channel in range(n_channels):
            selected = nonzero[start:stop, channel]
            rows = (
                slice(start, stop)
                if selected.all()
                else start + np.flatnonzero(selected)
            )
            if stop > start and selected.any():
                factor = added_rows[rows]
                if not unit:
                    factor = factor * weights[rows, channel, None]
                moments[:, :split, channel] = factor.T @ base_rows[rows]
                moments[:, split:, channel] = factor.T @ new_rows[rows]
        np.take(flat, straight, axis=0, out=low)
        np.take(flat, crossed, axis=0, out=other)
        np.add(low, other, out=low)
        np.multiply(scale, low, out=low)
        pair[block][:, kernels] = low
    return pair


# ---------------------------------------------------------------------------
# Kernel index groups, as plain integers for the reducer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KernelIndex:
    """Where each kernel writes in the output, as arrays rather than objects.

    This is the whole of what the reducer needs to know about a kernel
    configuration, which keeps ``Model`` out of the arithmetic.
    """

    n_kernels: int
    burden_indices: np.ndarray
    cross_indices: np.ndarray
    cross_left: np.ndarray
    cross_right: np.ndarray
    diag_indices: np.ndarray

    @classmethod
    def from_layout(cls, layout) -> KernelIndex:
        pairs = np.asarray(layout.cross_pairs, dtype=np.intp).reshape(-1, 2)
        return cls(
            n_kernels=layout.n_kernels,
            burden_indices=np.asarray(layout.burden_indices, dtype=np.intp),
            cross_indices=np.asarray(layout.cross_indices, dtype=np.intp),
            cross_left=pairs[:, 0],
            cross_right=pairs[:, 1],
            diag_indices=np.asarray(layout.diagonal_indices, dtype=np.intp),
        )


# ---------------------------------------------------------------------------
# The statistics
# ---------------------------------------------------------------------------


COVAR_PROJECTION_KEYS = (
    "numerator_weights",
    "denominator_weights",
)


def _select_covar_extension(extensions, name, with_indep=None):
    """The covar extension of kernel ``name``; with ``with_indep`` False, an
    extension computed with its independent kernel D gives the one without,
    its moments with D's row and column left out."""
    if not isinstance(name, str):
        raise TypeError("extra_covar_kernel must be a string")
    if name not in extensions:
        raise KeyError(f"unknown covar kernel: {name!r}")
    extension = extensions[name]
    has_indep = len(extension.new_indices) > 1
    if with_indep and not has_indep:
        raise ValueError(
            f"covar kernel {name!r} was computed without extra_covar_with_indep"
        )
    if with_indep is not False or not has_indep:
        return extension
    d = int(extension.new_indices[0])
    keep = np.delete(np.arange(extension.layout.n_kernels), d)
    layout = extension.layout
    return replace(
        extension,
        trace=extension.trace[:, 1:],
        quadform=extension.quadform[:, 1:],
        pair_trace=np.delete(extension.pair_trace[:, 1:], d, axis=2),
        layout=replace(
            layout,
            kernel_ids=tuple(layout.kernel_ids[i] for i in keep),
            independent_indices=tuple(i for i in layout.independent_indices if i != d),
            kernel_groups=tuple(layout.kernel_groups[i] for i in keep),
        ),
        payload=replace(
            extension.payload,
            **{
                key: np.delete(getattr(extension.payload, key), d, axis=1)
                for key in COVAR_PROJECTION_KEYS
            },
        ),
    )


@dataclass(frozen=True)
class ExtraEnrichCols:
    total_hsq_weights: np.ndarray
    annot_hsq_weights: np.ndarray
    annot_het: np.ndarray
    column: str
    burden_cov: np.ndarray | None = None
    burden_beta: np.ndarray | None = None


@dataclass(frozen=True)
class CovarPayload:
    kernel_group: str
    numerator_weights: np.ndarray
    denominator_weights: np.ndarray
    n_genes: np.ndarray
    n_pairs: np.ndarray


def _compact_rows(ext):
    """Whether a per-gene burden extension keeps only the diagonal-kernel
    columns of its pair rows."""
    return ext.pair_trace.shape[2] != ext.layout.n_kernels


def _full_pair_rows(parent, ext):
    """An extension's pair rows over every kernel, the burden and cross
    columns of compact rows from the burden grams of ``parent``, the per-gene
    statistics that hold it."""
    if not _compact_rows(ext):
        return ext.pair_trace
    layout = ext.layout
    pair = np.zeros((len(ext.pair_trace), len(ext.new_indices), layout.n_kernels))
    pair[:, :, list(layout.diagonal_indices)] = ext.pair_trace
    _fill_burden_pair_rows(
        parent, layout, ext.new_indices, ext.payload.burden_cov, pair
    )
    return pair


@dataclass(frozen=True)
class ExtSuffStats:
    """One named extension's added moments, actual layout, and typed readout.

    Per-gene moments have gene-leading axes. JK moments have block-leading
    axes and a final channel axis containing unweighted then annotation sums.
    Only rectangular added-kernel rows are retained, never sibling products.
    A per-gene burden extension of a model without within-gene groups keeps
    only the diagonal-kernel columns of ``pair_trace``, in
    ``layout.diagonal_indices`` order: its burden and cross columns are
    products of the burden grams in the parent and ``payload.burden_cov``.
    """

    trace: np.ndarray
    quadform: np.ndarray
    pair_trace: np.ndarray
    layout: KernelLayout
    base_to_extended: np.ndarray
    payload: ExtraEnrichCols | CovarPayload

    @property
    def new_indices(self):
        return np.setdiff1d(np.arange(self.layout.n_kernels), self.base_to_extended)

    @property
    def kernel_labels(self):
        return tuple(kernel.label for kernel in self.layout.kernel_ids)

    @property
    def burden_labels(self):
        return self.layout.burden_labels

    @property
    def blocks(self):
        return {
            key + suffix: values[..., 0] if suffix == "0" else values[..., 1:]
            for key, values in (
                ("pt", self.pair_trace),
                ("tr", self.trace),
                ("qf", self.quadform),
            )
            for suffix in ("0", "1")
        }


def _layout_from_dict(value):
    from kasm.kernels import KernelId

    return KernelLayout(
        **{
            key: tuple(KernelId(**item) for item in items)
            if key == "kernel_ids"
            else tuple(tuple(item) for item in items)
            if key == "cross_pairs"
            else tuple(items)
            for key, items in value.items()
        }
    )


def _validate_extensions(parent, *, aggregated):
    n_rows = parent.n_jk_blocks if aggregated else parent.n_genes
    n_base = parent.layout.n_kernels if aggregated else parent.n_kernels
    channels = (len(parent.gene_annot_names) + 1,) if aggregated else ()
    parent_labels = parent.kernel_labels
    for namespace, payload_type in (
        ("burden", ExtraEnrichCols),
        ("covar", CovarPayload),
    ):
        for name, ext in getattr(parent, namespace + "_extensions").items():
            if not isinstance(ext, ExtSuffStats) or not isinstance(
                ext.payload, payload_type
            ):
                raise TypeError(
                    f"{namespace} extension {name!r} requires typed ExtSuffStats"
                )
            if not isinstance(ext.layout, KernelLayout):
                raise TypeError("extension requires an actual KernelLayout")
            labels = ext.kernel_labels
            if (
                len(ext.layout.kernel_groups) != ext.layout.n_kernels
                or len(set(labels)) != ext.layout.n_kernels
            ):
                raise ValueError("invalid extension layout kernel identities/groups")
            old = np.asarray(ext.base_to_extended)
            if (
                old.shape != (n_base,)
                or old.dtype.kind not in "iu"
                or len(np.unique(old)) != n_base
                or np.any(old < 0)
                or np.any(old >= ext.layout.n_kernels)
            ):
                raise ValueError("invalid extension base-kernel mapping")
            if tuple(labels[i] for i in old) != parent_labels:
                raise ValueError("extension layout does not match parent kernels")
            if aggregated and (
                ext.layout.kernel_group_names != parent.layout.kernel_group_names
                or tuple(ext.layout.kernel_groups[i] for i in old)
                != parent.layout.kernel_groups
            ):
                raise ValueError("extension kernel groups do not match parent layout")
            n_new = len(ext.new_indices)
            if not n_new:
                raise ValueError("extension must add at least one kernel")
            if namespace == "covar":
                kinds = tuple(ext.layout.kernel_ids[i].kind for i in ext.new_indices)
                if kinds not in (("C",), ("I", "C")) or not np.array_equal(
                    old, np.arange(n_base)
                ):
                    raise ValueError("covar extension layout must append [K] or [D,K]")
                group = ext.layout.kernel_group_names.index(ext.payload.kernel_group)
                if any(ext.layout.kernel_groups[i] != group for i in ext.new_indices):
                    raise ValueError(
                        "covar extension added kernels must share their owning group"
                    )
                if (
                    kinds == ("I", "C")
                    and ext.new_indices[0] not in ext.layout.independent_indices
                ):
                    raise ValueError(
                        "covar independent kernel must belong to the independent indices"
                    )
            expected = {
                "trace": (n_rows, n_new, *channels),
                "quadform": (n_rows, n_new, *channels),
                "pair_trace": (n_rows, n_new, ext.layout.n_kernels, *channels),
            }
            compact = (n_rows, n_new, len(ext.layout.diagonal_indices))
            if (
                not aggregated
                and namespace == "burden"
                and np.shape(ext.pair_trace) == compact
            ):
                expected["pair_trace"] = compact
            for key, shape in expected.items():
                value = getattr(ext, key)
                if np.shape(value) != shape or not np.isfinite(value).all():
                    raise ValueError(
                        f"invalid extension {name!r} {key}; expected finite {shape}"
                    )
            weights_shape = (n_rows, ext.layout.n_kernels) + (
                (len(parent.gene_annot_names),) if aggregated else ()
            )
            keys = (
                ("total_hsq_weights", "annot_hsq_weights")
                if namespace == "burden"
                else COVAR_PROJECTION_KEYS
            )
            for key in keys:
                value = getattr(ext.payload, key)
                if np.shape(value) != weights_shape or not np.isfinite(value).all():
                    raise ValueError(
                        f"invalid extension {name!r} {key}; expected finite {weights_shape}"
                    )
            counts = ("annot_het",) if namespace == "burden" else ("n_genes", "n_pairs")
            for key in counts:
                value = getattr(ext.payload, key)
                if (
                    np.shape(value) != (n_rows,)
                    or not np.isfinite(value).all()
                    or (namespace == "covar" and np.any(value < 0))
                ):
                    raise ValueError(f"invalid extension {name!r} {key}")
            if namespace == "burden":
                if ext.payload.column != name:
                    raise ValueError(
                        "burden extension column does not match its namespace key"
                    )
                if aggregated and (
                    ext.payload.burden_cov is not None
                    or ext.payload.burden_beta is not None
                ):
                    raise ValueError(
                        "JK extensions must not retain per-gene burden data"
                    )
                if not aggregated and (
                    ext.payload.burden_cov is None or ext.payload.burden_beta is None
                ):
                    raise ValueError("per-gene burden extensions require burden data")
            elif not aggregated and not np.isin(ext.payload.n_genes, (0, 1)).all():
                raise ValueError("per-gene covar eligibility must be Boolean")
            elif (
                not name.startswith(ext.payload.kernel_group + ":")
                or ext.payload.kernel_group not in ext.layout.kernel_group_names
            ):
                raise ValueError(
                    "covar extension names must be qualified by their kernel group"
                )


def _validate_maf(source, n_rows, *, n_annotations=None):
    """Check retained reporting tensors at the owning parent stage."""
    for name, ndim in (("maf_trace", 2), ("maf_independent_trace", 3)):
        value = getattr(source, name, None)
        if value is None:
            continue
        expected_ndim = ndim + (n_annotations is not None)
        if (
            value.ndim != expected_ndim
            or value.shape[0] != n_rows
            or (n_annotations is not None and value.shape[-1] != n_annotations)
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"invalid {name} reporting geometry or nonfinite moments")


def _save_maf(stored, source):
    for name in ("maf_trace", "maf_independent_trace"):
        value = getattr(source, name, None)
        stored["has_" + name] = np.array(value is not None)
        if value is not None:
            stored[name] = value


def _load_maf(stored):
    return {
        name: stored[name] if bool(stored["has_" + name]) else None
        for name in ("maf_trace", "maf_independent_trace")
    }


def _aggregate_maf(
    trace, layout, options, gene_kernel_mask, keep, annot, blocks, n_blocks
):
    from kasm.fitting import annotation_weighted_sums
    from kasm.kernels import KernelOptions

    if trace is None:
        return None

    def identity(kernel):
        return (
            kernel.kind,
            kernel.col,
            None if kernel.col2 == kernel.col else kernel.col2,
        )

    identities = [identity(kernel) for kernel in layout.kernel_ids]
    mapping = [
        identities.index(identity(kernel))
        for kernel in KernelOptions.from_recorded(
            {**options, "burden_by_maf": True}
        ).layout.kernel_ids
    ]
    return annotation_weighted_sums(
        (trace * gene_kernel_mask[:, mapping])[keep], annot, blocks, n_blocks
    )[1]


def _save_extensions(stored, parent):
    for namespace in ("burden", "covar"):
        extensions = getattr(parent, namespace + "_extensions")
        stored[namespace + "_extension_names"] = np.asarray(
            tuple(extensions), dtype=str
        )
        for position, ext in enumerate(extensions.values()):
            prefix = f"{namespace}_extension_{position}_"
            for key in ("trace", "quadform", "pair_trace", "base_to_extended"):
                stored[prefix + key] = getattr(ext, key)
            stored[prefix + "layout_json"] = np.array(json.dumps(asdict(ext.layout)))
            for key, value in vars(ext.payload).items():
                if value is not None:
                    stored[prefix + key] = np.asarray(value)


def _load_extensions(stored, namespace):
    extensions = {}
    for position, name in enumerate(stored[namespace + "_extension_names"].tolist()):
        prefix = f"{namespace}_extension_{position}_"
        if namespace == "burden":
            payload = ExtraEnrichCols(
                **{
                    key: stored[prefix + key]
                    for key in ("total_hsq_weights", "annot_hsq_weights", "annot_het")
                },
                column=str(stored[prefix + "column"]),
                burden_cov=stored.get(prefix + "burden_cov"),
                burden_beta=stored.get(prefix + "burden_beta"),
            )
        else:
            payload = CovarPayload(
                kernel_group=str(stored[prefix + "kernel_group"]),
                **{
                    key: stored[prefix + key]
                    for key in (*COVAR_PROJECTION_KEYS, "n_genes", "n_pairs")
                },
            )
        extensions[name] = ExtSuffStats(
            **{
                key: stored[prefix + key]
                for key in ("trace", "quadform", "pair_trace", "base_to_extended")
            },
            layout=_layout_from_dict(json.loads(str(stored[prefix + "layout_json"]))),
            payload=payload,
        )
    return extensions


@dataclass(frozen=True)
class SuffStats:
    """Per-gene base sufficient statistics, gene-major and packed.

    Attributes
    ----------
    pair_trace_upper : ndarray, shape (n_genes, packed_size(n_kernels))
    trace, quadform : ndarray, shape (n_genes, n_kernels)
    burden_cov_upper : ndarray, shape (n_genes, packed_size(n_burden))
    burden_beta : ndarray, shape (n_genes, n_burden)
    n_variants : ndarray, shape (n_genes,)
    genes, kernel_labels, burden_labels : tuple[str, ...]
    burden_extensions, covar_extensions : dict[str, ExtSuffStats]
        Separate optional burden and covar extensions computed with the shared base.
    """

    pair_trace_upper: np.ndarray
    trace: np.ndarray
    quadform: np.ndarray
    burden_cov_upper: np.ndarray
    burden_beta: np.ndarray
    n_variants: np.ndarray
    genes: tuple[str, ...]
    kernel_labels: tuple[str, ...]
    burden_labels: tuple[str, ...]
    total_het: np.ndarray
    burden_extensions: dict[str, ExtSuffStats] = field(default_factory=dict)
    covar_extensions: dict[str, ExtSuffStats] = field(default_factory=dict)
    maf_trace: np.ndarray | None = None
    maf_independent_trace: np.ndarray | None = None

    def __post_init__(self):
        if np.shape(self.total_het) != (self.n_genes,):
            raise ValueError("total heterozygosity must have one value per gene")
        _validate_maf(self, self.n_genes)
        _validate_extensions(self, aggregated=False)
        for annotation in self.burden_extensions:
            self._extension_indices(annotation)

    @property
    def n_genes(self) -> int:
        return len(self.genes)

    @property
    def n_kernels(self) -> int:
        return len(self.kernel_labels)

    @property
    def n_burden(self) -> int:
        return len(self.burden_labels)

    def pair_trace(self, gene: str | None = None, rows=None) -> np.ndarray:
        """Dense ``tr(K_i R_s K_j R_s)``, for one gene or stacked over genes."""
        if gene is not None and rows is not None:
            raise ValueError("pass either gene or rows, not both")
        packed = self.pair_trace_upper
        if gene is not None:
            packed = packed[self.genes.index(gene)]
        elif rows is not None:
            packed = packed[rows]
        return unpack_symmetric(packed, self.n_kernels)

    def burden_cov(self, gene: str | None = None, rows=None) -> np.ndarray:
        """Dense ``u_p' R_s u_q``, for one gene or stacked over genes."""
        if gene is not None and rows is not None:
            raise ValueError("pass either gene or rows, not both")
        packed = self.burden_cov_upper
        if gene is not None:
            packed = packed[self.genes.index(gene)]
        elif rows is not None:
            packed = packed[rows]
        return unpack_symmetric(packed, self.n_burden)

    def _extension_indices(base, annotation):
        extension = base.burden_extensions[annotation]
        old = np.asarray(extension.base_to_extended, dtype=np.intp)
        new = extension.new_indices
        try:
            old_burden = np.asarray(
                [extension.burden_labels.index(label) for label in base.burden_labels],
                dtype=np.intp,
            )
        except ValueError as error:
            raise ValueError("invalid extension base-burden mapping") from error
        if len(np.unique(old_burden)) != len(old_burden):
            raise ValueError("invalid extension base-burden mapping")
        new_burden = np.setdiff1d(np.arange(len(extension.burden_labels)), old_burden)
        expected = {
            "burden_cov": (
                base.n_genes,
                len(new_burden),
                len(extension.burden_labels),
            ),
            "burden_beta": (base.n_genes, len(new_burden)),
        }
        for name, shape in expected.items():
            value = getattr(extension.payload, name)
            if np.shape(value) != shape:
                raise ValueError(f"invalid extension {name} shape: expected {shape}")
        return old, new, old_burden, new_burden

    def with_burden_extension(base, annotation: str) -> SuffStats:
        extension = base.burden_extensions[annotation]
        old, new, old_burden, new_burden = base._extension_indices(annotation)
        n_kernels = len(extension.kernel_labels)
        trace = np.zeros((base.n_genes, n_kernels))
        quadform = np.zeros_like(trace)
        trace[:, old], quadform[:, old] = base.trace, base.quadform
        trace[:, new], quadform[:, new] = extension.trace, extension.quadform

        n_burden = len(extension.burden_labels)
        burden_beta = np.zeros((base.n_genes, n_burden))
        burden_beta[:, old_burden] = base.burden_beta
        burden_beta[:, new_burden] = extension.payload.burden_beta
        return SuffStats(
            pair_trace_upper=_extend_packed(
                base.pair_trace_upper,
                _full_pair_rows(base, extension),
                old,
                new,
                n_kernels,
            ),
            trace=trace,
            quadform=quadform,
            burden_cov_upper=_extend_packed(
                base.burden_cov_upper,
                extension.payload.burden_cov,
                old_burden,
                new_burden,
                n_burden,
            ),
            burden_beta=burden_beta,
            total_het=base.total_het,
            n_variants=base.n_variants,
            genes=base.genes,
            kernel_labels=extension.kernel_labels,
            burden_labels=extension.burden_labels,
            maf_independent_trace=base.maf_independent_trace,
        )

    def save(self, path) -> None:
        """Write the base and all compact extensions to one ``.npz``."""
        payload = dict(
            pair_trace_upper=self.pair_trace_upper,
            trace=self.trace,
            quadform=self.quadform,
            burden_cov_upper=self.burden_cov_upper,
            burden_beta=self.burden_beta,
            total_het=self.total_het,
            n_variants=self.n_variants,
            genes=np.array(self.genes, dtype=str),
            kernel_labels=np.array(self.kernel_labels, dtype=str),
            burden_labels=np.array(self.burden_labels, dtype=str),
        )
        _save_maf(payload, self)
        _save_extensions(payload, self)
        np.savez(path, **payload)

    @classmethod
    def load(cls, path) -> SuffStats:
        """Read the base and all compact extensions from one ``.npz``."""
        with np.load(path, allow_pickle=False) as stored:
            return cls(
                pair_trace_upper=stored["pair_trace_upper"],
                trace=stored["trace"],
                quadform=stored["quadform"],
                burden_cov_upper=stored["burden_cov_upper"],
                burden_beta=stored["burden_beta"],
                total_het=stored["total_het"],
                n_variants=stored["n_variants"],
                genes=tuple(stored["genes"].tolist()),
                kernel_labels=tuple(stored["kernel_labels"].tolist()),
                burden_labels=tuple(stored["burden_labels"].tolist()),
                burden_extensions=_load_extensions(stored, "burden"),
                covar_extensions=_load_extensions(stored, "covar"),
                **_load_maf(stored),
            )


@dataclass(frozen=True)
class JKSuffStats:
    """Baseline and all prepared extensions, aggregated over aligned gene blocks.

    The actual layout owns kernel identities and index groups. Generation
    configuration is retained for scoring, not for reconstructing the layout.
    Extension moments and readout payloads are owned by this parent.
    """

    blocks: dict[str, np.ndarray]
    genes: tuple[str, ...]
    layout: KernelLayout
    excluded_genes: tuple[str, ...] | dict[str, tuple[str, ...]]
    n_jk_blocks: int
    gene_blocks: np.ndarray
    total_het: np.ndarray
    sample_size: float
    gene_annot_names: tuple[str, ...]
    kernel_options: dict
    burden_extensions: dict[str, ExtSuffStats] = field(default_factory=dict)
    covar_extensions: dict[str, ExtSuffStats] = field(default_factory=dict)
    maf_trace: np.ndarray | None = None
    maf_independent_trace: np.ndarray | None = None

    def __post_init__(self):
        from kasm import fitting
        from kasm.kernels import KernelLayout

        if not isinstance(self.layout, KernelLayout):
            raise TypeError("jackknife statistics require an actual KernelLayout")
        if self.n_jk_blocks < 1:
            raise ValueError("n_jk_blocks must be at least 1")
        if set(self.blocks) != set(fitting.ANNOTATION_BLOCK_KEYS):
            raise ValueError("jackknife block keys do not match the current format")
        expected = fitting.empty_annotation_blocks(
            0, self.layout.n_kernels, len(self.gene_annot_names)
        )
        if any(
            value.shape != (self.n_jk_blocks, *expected[key].shape[1:])
            for key, value in self.blocks.items()
        ):
            raise ValueError(
                "jackknife block arrays do not match layout and annotations"
            )
        gene_blocks = np.asarray(self.gene_blocks, dtype=np.intp)
        if gene_blocks.shape != (len(self.genes),):
            raise ValueError("gene_blocks must contain one label per gene")
        if (gene_blocks < 0).any() or (gene_blocks >= self.n_jk_blocks).any():
            raise ValueError("gene_blocks labels are outside the requested block range")
        object.__setattr__(self, "gene_blocks", gene_blocks)
        if isinstance(self.excluded_genes, dict):
            object.__setattr__(
                self,
                "excluded_genes",
                {name: tuple(values) for name, values in self.excluded_genes.items()},
            )
        else:
            object.__setattr__(self, "excluded_genes", tuple(self.excluded_genes))
        if np.shape(self.total_het) != (self.n_jk_blocks,):
            raise ValueError("total heterozygosity must have one value per block")
        _validate_maf(self, self.n_jk_blocks, n_annotations=len(self.gene_annot_names))
        _validate_extensions(self, aggregated=True)

    def validate_jk_shape(
        self, *, exclude_genes=None, n_jk_blocks=None, gene_blocks=None
    ):
        if n_jk_blocks is not None and n_jk_blocks != self.n_jk_blocks:
            raise ValueError("JK cache n_jk_blocks does not match request")
        if gene_blocks is not None and not np.array_equal(
            np.asarray(gene_blocks), self.gene_blocks
        ):
            raise ValueError("JK cache gene_blocks do not match request")
        if exclude_genes is None:
            return
        requested = _normalize_excluded_genes(
            exclude_genes,
            self.genes,
            tuple((self.kernel_options.get("kernel_groups") or {}).keys()),
        )
        if requested != self.excluded_genes:
            raise ValueError(
                "JK cache exclusions do not match request; for other exclusions, call "
                "model.compute_jk_suffstats(exclude_genes=...) first"
            )

    @property
    def kernel_labels(self):
        return tuple(kernel.label for kernel in self.layout.kernel_ids)

    @property
    def burden_labels(self):
        return self.layout.burden_labels

    @property
    def heritable(self):
        return np.asarray(self.layout.heritable_indices, dtype=np.intp)

    @property
    def overdispersion(self):
        return np.asarray(self.layout.overdispersion_indices, dtype=np.intp)

    @property
    def n_genes(self):
        if isinstance(self.excluded_genes, dict):
            return None
        return int(np.asarray(self.blocks["ng"]).sum())

    @property
    def live_blocks(self):
        return np.flatnonzero(np.asarray(self.blocks["ng"]) > 0)

    @cached_property
    def totals(self):
        totals = {key: value.sum(axis=0) for key, value in self.blocks.items()}
        for value in totals.values():
            value.setflags(write=False)
        return totals

    @cached_property
    def options(self):
        from kasm.kernels import KernelOptions

        return KernelOptions.from_recorded(self.kernel_options)

    def save(self, path):
        arrays = {f"block_{key}": value for key, value in self.blocks.items()}
        arrays.update(
            layout_json=np.array(json.dumps(asdict(self.layout))),
            genes=np.array(self.genes, dtype=str),
            excluded_genes_json=np.array(json.dumps(self.excluded_genes)),
            n_jk_blocks=np.array(self.n_jk_blocks),
            gene_blocks=self.gene_blocks,
            sample_size=np.array(self.sample_size),
            gene_annot_names=np.array(self.gene_annot_names, dtype=str),
            kernel_options_json=np.array(json.dumps(self.kernel_options)),
            total_het=self.total_het,
        )
        _save_maf(arrays, self)
        _save_extensions(arrays, self)
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path, *, exclude_genes=None, n_jk_blocks=None):
        from kasm import fitting

        with np.load(path, allow_pickle=False) as stored:
            loaded = cls(
                blocks={
                    key: stored[f"block_{key}"] for key in fitting.ANNOTATION_BLOCK_KEYS
                },
                layout=_layout_from_dict(json.loads(str(stored["layout_json"]))),
                genes=tuple(stored["genes"].tolist()),
                excluded_genes=json.loads(str(stored["excluded_genes_json"])),
                n_jk_blocks=int(stored["n_jk_blocks"]),
                gene_blocks=stored["gene_blocks"],
                sample_size=float(stored["sample_size"]),
                gene_annot_names=tuple(stored["gene_annot_names"].tolist()),
                kernel_options=json.loads(str(stored["kernel_options_json"])),
                total_het=stored["total_het"],
                burden_extensions=_load_extensions(stored, "burden"),
                covar_extensions=_load_extensions(stored, "covar"),
                **_load_maf(stored),
            )
        loaded.validate_jk_shape(exclude_genes=exclude_genes, n_jk_blocks=n_jk_blocks)
        return loaded


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


_SWEEP_VARIANTS = 1 << 18


def compute_suffstats(model, extra_enrich_cols=None) -> SuffStats:
    """Compute a shared base and compact annotation extensions in one LD pass.

    The compiled sweep visits each gene once and writes the base statistics
    and every burden extension's added rows.
    """
    annotations = tuple(dict.fromkeys(extra_enrich_cols or ()))
    extended = {a: model._with_burden_column(a) for a in annotations}
    dataset, layout = model.dataset, model.layout
    n_genes = dataset.n_genes
    base_labels = tuple(kernel.label for kernel in layout.kernel_ids)
    base = dict(
        pair_trace_upper=np.zeros((n_genes, packed_size(layout.n_kernels))),
        trace=np.zeros((n_genes, layout.n_kernels)),
        quadform=np.zeros((n_genes, layout.n_kernels)),
        burden_cov_upper=np.zeros((n_genes, packed_size(layout.n_burden))),
        burden_beta=np.zeros((n_genes, layout.n_burden)),
        n_variants=np.asarray(
            [dataset.variants_per_gene[gene] for gene in dataset.genes], dtype=np.int64
        ),
        total_het=np.zeros(n_genes),
    )
    targets = [
        dict(
            _sweep_kernels(layout, np.arange(layout.n_burden)),
            rows=np.zeros(0, dtype=np.int32),
            columns=np.zeros(0, dtype=np.int32),
            burden=np.arange(layout.n_burden, dtype=np.int32),
            new_burden=np.zeros(0, dtype=np.int32),
            annotation=-1,
            pair=base["pair_trace_upper"],
            trace=base["trace"],
            quad=base["quadform"],
            gram=base["burden_cov_upper"],
            beta=base["burden_beta"],
        )
    ]
    base_diagonal = [layout.kernel_ids[i] for i in layout.diagonal_indices]
    extensions, new_columns = {}, []
    for position, (annotation, value) in enumerate(extended.items()):
        ext_layout = value.layout
        if [
            ext_layout.kernel_ids[i] for i in ext_layout.diagonal_indices
        ] != base_diagonal:
            raise ValueError("a burden extension must keep the diagonal kernels")
        labels = tuple(kernel.label for kernel in ext_layout.kernel_ids)
        mapping = np.asarray(
            [labels.index(label) for label in base_labels], dtype=np.intp
        )
        new = np.setdiff1d(np.arange(ext_layout.n_kernels), mapping)
        index = KernelIndex.from_layout(ext_layout)
        if not np.isin(new, np.r_[index.burden_indices, index.cross_indices]).all():
            raise ValueError("a burden extension must add only burden/cross kernels")
        old_burden = np.asarray(
            [ext_layout.burden_labels.index(label) for label in layout.burden_labels],
            dtype=np.intp,
        )
        new_burden = np.setdiff1d(np.arange(ext_layout.n_burden), old_burden)
        columns = np.empty(ext_layout.n_burden, dtype=np.int32)
        columns[old_burden] = np.arange(layout.n_burden)
        columns[new_burden] = (
            layout.n_burden + len(new_columns) + np.arange(len(new_burden))
        )
        new_columns.extend(
            (value, ext_layout.burden_indices[i], position) for i in new_burden
        )
        compact = model.options.within_gene_group_col is None
        pair_columns = (
            np.asarray(ext_layout.diagonal_indices, dtype=np.int32)
            if compact
            else np.arange(ext_layout.n_kernels, dtype=np.int32)
        )
        arrays = dict(
            pair_trace=np.zeros((n_genes, len(new), len(pair_columns))),
            trace=np.zeros((n_genes, len(new))),
            quadform=np.zeros((n_genes, len(new))),
            burden_cov=np.zeros((n_genes, len(new_burden), ext_layout.n_burden)),
            burden_beta=np.zeros((n_genes, len(new_burden))),
            total_hsq_weights=np.zeros((n_genes, ext_layout.n_kernels)),
            annot_hsq_weights=np.zeros((n_genes, ext_layout.n_kernels)),
            annot_het=np.zeros(n_genes),
        )
        extensions[annotation] = (mapping, arrays)
        targets.append(
            dict(
                _sweep_kernels(ext_layout, columns),
                rows=new.astype(np.int32),
                columns=pair_columns,
                burden=columns,
                new_burden=new_burden.astype(np.int32),
                annotation=position,
                pair=arrays["pair_trace"],
                trace=arrays["trace"],
                quad=arrays["quadform"],
                gram=arrays["burden_cov"],
                beta=arrays["burden_beta"],
                total_weights=arrays["total_hsq_weights"],
                annot_weights=arrays["annot_hsq_weights"],
                annot_het=arrays["annot_het"],
            )
        )
    owner = np.r_[
        np.full(layout.n_burden, -1), [position for *_, position in new_columns]
    ].astype(np.int32)

    independent_traces = None
    if model.options.maf_col is not None and model.options.maf_bins:
        independent_traces = np.zeros(
            (n_genes, len(layout.independent_indices), len(model.options.maf_bins))
        )
    diagonal_positions = [
        layout.diagonal_indices.index(i) for i in layout.independent_indices
    ]

    started = time.monotonic()
    logger.info(
        "event=suffstats_start variants=%d genes=%d kernels=%d",
        dataset.n_variants,
        n_genes,
        layout.n_kernels,
    )
    blocks = dataset._panel_blocks()
    scale = model.variant_scale()
    beta_tilde = dataset.beta / (dataset.se**2 * dataset.sample_size)
    partition = model.burden_partition_codes()
    gene_offset = np.asarray(
        [0, *(dataset.gene_slice(gene).stop for gene in dataset.genes)], dtype=np.int64
    )
    for g0, g1 in _gene_chunks(gene_offset, _SWEEP_VARIANTS):
        rows = slice(int(gene_offset[g0]), int(gene_offset[g1]))
        # The sweep reads column-major designs: one contiguous row per column.
        n_base = len(layout.burden_indices)
        design = np.empty((n_base + len(new_columns), rows.stop - rows.start))
        model._design(layout.burden_indices, None, rows, out=design[:n_base])
        for position, (value, kernel, _) in enumerate(new_columns, n_base):
            value._design([kernel], None, rows, out=design[position : position + 1])
        diagonal = model._design(layout.diagonal_indices, None, rows)
        r_diag = np.empty(rows.stop - rows.start)
        data = dict(
            _sweep_ld(blocks, g0, g1, rows),
            gene_offset=gene_offset[g0 : g1 + 1] - gene_offset[g0],
            scale=np.ascontiguousarray(scale[rows]),
            beta=np.ascontiguousarray(beta_tilde[rows]),
            design=design,
            owner=owner,
            partition=None if partition is None else partition[rows].astype(np.int32),
            diag=np.ascontiguousarray(diagonal.T),
            annotation=np.stack([dataset.variant_values(a)[rows] for a in annotations])
            if annotations
            else None,
            total_het=base["total_het"][g0:g1],
            r_diag=r_diag,
        )
        _core.gene_sweep(
            data, [_target_slice(target, g0, g1) for target in targets], False
        )
        starts = gene_offset[g0:g1] - gene_offset[g0]
        if independent_traces is not None:
            membership = np.column_stack(
                [mask[rows] for mask in model._maf_masks.values()]
            )
            independent_traces[g0:g1] = np.add.reduceat(
                np.einsum(
                    "v,vi,vm->vim", r_diag, diagonal[:, diagonal_positions], membership
                ),
                starts,
                axis=0,
            )
        logger.info(
            "event=suffstats_progress genes=%d/%d elapsed_seconds=%.3f",
            g1,
            n_genes,
            time.monotonic() - started,
        )
    covar_arrays, covar_groups = _covar_suffstats(model, beta_tilde)
    logger.info(
        "event=suffstats_complete elapsed_seconds=%.3f variants=%d genes=%d",
        time.monotonic() - started,
        dataset.n_variants,
        n_genes,
    )
    stats = SuffStats(
        **base,
        genes=tuple(dataset.genes),
        kernel_labels=base_labels,
        burden_labels=layout.burden_labels,
        maf_trace=_maf_split_trace(model),
        maf_independent_trace=independent_traces,
    )
    result = {}
    for annotation, (mapping, values) in extensions.items():
        result[annotation] = ExtSuffStats(
            trace=values["trace"],
            quadform=values["quadform"],
            pair_trace=values["pair_trace"],
            layout=extended[annotation].layout,
            base_to_extended=mapping,
            payload=ExtraEnrichCols(
                **{
                    key: values[key]
                    for key in ("total_hsq_weights", "annot_hsq_weights", "annot_het")
                },
                column=annotation,
                burden_cov=values["burden_cov"],
                burden_beta=values["burden_beta"],
            ),
        )
    covar_extensions = {}
    from kasm.kernels import KernelId

    for name, values in covar_arrays.items():
        group = covar_groups[name]
        with_indep = model.options.kernel_groups[group]["extra_covar_with_indep"]
        added = (
            (KernelId("I", name + ":covar_indep"), KernelId("C", name))
            if with_indep
            else (KernelId("C", name),)
        )
        augmented = replace(
            layout,
            kernel_ids=(*layout.kernel_ids, *added),
            independent_indices=(*layout.independent_indices, layout.n_kernels)
            if with_indep
            else layout.independent_indices,
            kernel_groups=(
                *layout.kernel_groups,
                *((layout.kernel_group_names.index(group),) * len(added)),
            ),
        )
        covar_extensions[name] = ExtSuffStats(
            **{key: values[key] for key in ("trace", "quadform", "pair_trace")},
            layout=augmented,
            base_to_extended=np.arange(layout.n_kernels),
            payload=CovarPayload(
                kernel_group=group,
                **{key: values[key] for key in COVAR_PROJECTION_KEYS},
                n_genes=values["eligible"],
                n_pairs=values["pair_counts"],
            ),
        )
    return replace(stats, burden_extensions=result, covar_extensions=covar_extensions)


def _maf_split_model(model):
    """The model with its burden kernels split by MAF bin, for MAF reports."""
    from kasm.model import Model

    options = model.options
    return Model(
        model.dataset,
        replace(
            options,
            burden_by_maf=True,
            burden_cols=None if options.kernel_groups else options.burden_cols,
        ),
    )


def _maf_split_trace(model):
    """Each gene's trace of every kernel of the MAF-split model, None when the
    model has no MAF bins or is split already."""
    if not model.options.maf_bins or model.options.burden_by_maf:
        return None
    from kasm import _core

    dataset, split = model.dataset, _maf_split_model(model)
    layout, partition = split.layout, model.burden_partition_codes()
    blocks, scale = dataset._panel_blocks(), model.variant_scale()
    gene_offset = np.asarray(
        [0, *(dataset.gene_slice(gene).stop for gene in dataset.genes)], dtype=np.int64
    )
    trace = np.empty((dataset.n_genes, layout.n_kernels))
    kernels = _sweep_kernels(layout, np.arange(layout.n_burden))
    none = np.zeros(0, dtype=np.int32)
    for g0, g1 in _gene_chunks(gene_offset, _SWEEP_VARIANTS):
        rows = slice(int(gene_offset[g0]), int(gene_offset[g1]))
        data = dict(
            _sweep_ld(blocks, g0, g1, rows),
            gene_offset=gene_offset[g0 : g1 + 1] - gene_offset[g0],
            scale=np.ascontiguousarray(scale[rows]),
            beta=np.zeros(rows.stop - rows.start),
            design=np.ascontiguousarray(
                split._design(layout.burden_indices, None, rows).T
            ),
            owner=np.full(layout.n_burden, -1, dtype=np.int32),
            partition=None if partition is None else partition[rows].astype(np.int32),
            diag=np.ascontiguousarray(
                split._design(layout.diagonal_indices, None, rows).T
            ),
            annotation=None,
            total_het=None,
            r_diag=None,
        )
        target = dict(
            kernels,
            rows=none,
            columns=none,
            burden=np.arange(layout.n_burden, dtype=np.int32),
            new_burden=none,
            annotation=-1,
            trace=trace[g0:g1],
        )
        _core.gene_sweep(data, [target], True)
    return trace


def _sweep_kernels(layout, burden_columns):
    """Each kernel's kind, design columns and multiplier for the sweep."""
    index = KernelIndex.from_layout(layout)
    columns = np.asarray(burden_columns, dtype=np.int32)
    kind = np.full(layout.n_kernels, -1, dtype=np.int32)
    p = np.zeros(layout.n_kernels, dtype=np.int32)
    q = np.zeros(layout.n_kernels, dtype=np.int32)
    c = np.zeros(layout.n_kernels)
    kind[index.burden_indices] = 0
    p[index.burden_indices] = q[index.burden_indices] = columns
    c[index.burden_indices] = 1.0
    kind[index.cross_indices] = 0
    p[index.cross_indices] = columns[index.cross_left]
    q[index.cross_indices] = columns[index.cross_right]
    c[index.cross_indices] = 2.0
    heritable = set(layout.independent_indices)
    for position, kernel in enumerate(index.diag_indices):
        kind[kernel] = 1 if kernel in heritable else 2
        p[kernel] = position
    if (kind < 0).any():
        raise ValueError("every kernel must be burden, cross or diagonal")
    return dict(kind=kind, p=p, q=q, c=c)


def _gene_chunks(gene_offset, n_variants):
    """Consecutive gene ranges of about ``n_variants`` variants each."""
    start = 0
    n_genes = len(gene_offset) - 1
    while start < n_genes:
        stop = int(
            np.searchsorted(gene_offset, gene_offset[start] + n_variants, side="right")
        )
        stop = min(max(stop - 1, start + 1), n_genes)
        yield start, stop
        start = stop


def _sweep_ld(blocks, g0, g1, rows):
    return dict(
        located=blocks.located[rows],
        block=blocks.block[g0:g1],
        row_offset=blocks.row_offset,
        indptr_offset=blocks.indptr_offset,
        nnz_offset=blocks.nnz_offset,
        indptr=blocks.indptr,
        indices=blocks.indices,
        data=blocks.data,
        mean=blocks.mean,
    )


def _target_slice(target, g0, g1):
    outputs = (
        "pair",
        "trace",
        "quad",
        "gram",
        "beta",
        "total_weights",
        "annot_weights",
        "annot_het",
    )
    return {
        key: value[g0:g1] if key in outputs and value is not None else value
        for key, value in target.items()
    }


def _covar_suffstats(model, beta_tilde):
    """Covar extensions: a chunk of genes at a time, every kernel's moments
    against the genes' scaled LD in one compiled pass."""
    if not model.options.extra_covar_kernel_functions():
        return {}, {}
    if model.options.within_gene_group_col is not None:
        raise ValueError(
            "extra_covar_kernel_fun cannot be combined with within_gene_group_col"
        )
    from kasm.covar import _NAMES_CHANGED, _covar_kernels, _kernel_error

    dataset, layout = model.dataset, model.layout
    index = KernelIndex.from_layout(layout)
    diagonal_position = {k: p for p, k in enumerate(layout.diagonal_indices)}
    independent = layout.independent_indices
    positions = {
        key: np.ascontiguousarray(value, dtype=np.int64)
        for key, value in dict(
            burden_index=index.burden_indices,
            cross_left=index.cross_left,
            cross_right=index.cross_right,
            cross_index=index.cross_indices,
            diag_index=index.diag_indices,
            independent_index=independent,
            independent_column=[diagonal_position[k] for k in independent],
        ).items()
    }
    genes = dataset.genes
    n_genes, n_base = dataset.n_genes, layout.n_kernels
    blocks = dataset._panel_blocks()
    scale = model.variant_scale()
    gene_offset = np.asarray(
        [0, *(dataset.gene_slice(gene).stop for gene in genes)], dtype=np.int64
    )
    covar_arrays, groups = {}, {}
    for g0, g1 in _gene_chunks(gene_offset, _SWEEP_VARIANTS):
        rows = slice(int(gene_offset[g0]), int(gene_offset[g1]))
        offset = gene_offset[g0 : g1 + 1] - gene_offset[g0]
        kernels = _covar_kernels(model, genes[g0:g1], offset)
        if not covar_arrays:
            for name, (group, _) in kernels.items():
                groups[name] = group
                added = 1 + model.options.kernel_groups[group]["extra_covar_with_indep"]
                width = n_base + added
                covar_arrays[name] = {
                    "pair_trace": np.empty((n_genes, added, width)),
                    "trace": np.empty((n_genes, added)),
                    "quadform": np.empty((n_genes, added)),
                    "numerator_weights": np.empty((n_genes, width)),
                    "denominator_weights": np.empty((n_genes, width)),
                    "pair_counts": np.empty(n_genes, dtype=np.int64),
                    "eligible": np.empty(n_genes, dtype=np.uint8),
                }
        elif list(kernels) != list(covar_arrays):
            raise ValueError(_NAMES_CHANGED)
        problem = _core.covar_moments(
            dict(
                _sweep_ld(blocks, g0, g1, rows),
                **positions,
                gene_offset=offset,
                scale=np.ascontiguousarray(scale[rows]),
                beta=np.ascontiguousarray(beta_tilde[rows]),
                burden=model._design(layout.burden_indices, None, rows).T,
                diag=model._design(layout.diagonal_indices, None, rows).T,
                n_base=n_base,
                kernels=[
                    dict(
                        pairs,
                        with_indep=covar_arrays[name]["trace"].shape[1] == 2,
                        **{key: out[g0:g1] for key, out in covar_arrays[name].items()},
                    )
                    for name, (_, pairs) in kernels.items()
                ],
            )
        )
        if problem:
            kernel, gene, text = problem
            raise _kernel_error(list(kernels)[kernel], genes[g0 + gene], text)
    for out in covar_arrays.values():
        out["eligible"] = out["eligible"].astype(bool)
    return covar_arrays, groups


def _normalize_excluded_genes(exclude_genes, genes, kernel_group_names):
    """Canonicalize one flat selection or one selection per configured group."""
    from collections.abc import Mapping

    genes = tuple(genes)
    groups = tuple(kernel_group_names)
    if isinstance(exclude_genes, Mapping):
        if not groups or set(exclude_genes) != set(groups):
            raise ValueError("exclude_genes keys must match kernel groups")
        result = {name: tuple(sorted(set(exclude_genes[name]))) for name in groups}
        if len(set(result.values())) == 1:
            result = next(iter(result.values()))
    else:
        selected = tuple(sorted(set(exclude_genes)))
        result = selected
    values = result.values() if isinstance(result, dict) else (result,)
    unknown = set().union(*map(set, values)) - set(genes)
    if unknown:
        raise KeyError(f"excluded units are not in this model: {sorted(unknown)[:5]}")
    return result


def _get_gene_group_mask(genes, excluded_genes, group_names, covariance_groups):
    """Gene × group mask; True retains a gene, cross groups require both parents.

    Columns follow group_names. Shared exclusions are broadcast to every group.
    """
    if not isinstance(excluded_genes, dict):
        return np.broadcast_to(
            ~np.isin(genes, excluded_genes)[:, None],
            (len(genes), len(group_names)),
        )
    columns = {name: ~np.isin(genes, excluded_genes[name]) for name in excluded_genes}
    for name, (left, right) in (covariance_groups or {}).items():
        columns[name] = columns[left] & columns[right]
    return np.column_stack([columns[name] for name in group_names])


def _group_pair_classes(row_groups, column_groups, gene_group_mask):
    """The class of each pair moment, over the broadcast row and column kernel
    groups: its pair of groups, a column of ``_retained_group_pairs``."""
    return (
        (row_groups * gene_group_mask.shape[1] + column_groups).ravel().astype(np.int32)
    )


def _retained_group_pairs(gene_group_mask):
    """Gene × pair of groups mask, as bytes: a gene retains a pair of kernel
    groups where it retains both."""
    return (
        (gene_group_mask[:, :, None] & gene_group_mask[:, None, :])
        .reshape(len(gene_group_mask), -1)
        .astype(np.uint8)
    )


def compute_jk_suffstats(
    suffstats: SuffStats,
    *,
    exclude_genes,
    gene_annot: np.ndarray,
    sample_size: float,
    gene_annot_names,
    kernel_options: dict,
    layout,
    n_jk_blocks=100,
    gene_blocks=None,
) -> JKSuffStats:
    """Aggregate retained per-gene moments, without LD or design reconstruction."""
    from kasm import fitting

    if not isinstance(suffstats, SuffStats):
        raise TypeError("compute_jk_suffstats requires retained per-gene SuffStats")
    if n_jk_blocks < 1:
        raise ValueError("n_jk_blocks must be at least 1")
    excluded_genes = _normalize_excluded_genes(
        exclude_genes,
        suffstats.genes,
        tuple((kernel_options.get("kernel_groups") or {}).keys()),
    )
    block_of, _, _ = fitting.jackknife_blocks(
        suffstats.genes,
        fitting.assign_jackknife_blocks(suffstats.n_genes, n_jk_blocks)
        if gene_blocks is None
        else gene_blocks,
        n_jk_blocks,
    )
    gene_annot = fitting.validate_gene_annotations(gene_annot)
    if gene_annot.shape != (suffstats.n_genes, len(gene_annot_names)):
        raise ValueError("gene annotations must align with retained genes and names")
    grouped = isinstance(excluded_genes, dict)
    gene_group_mask = _get_gene_group_mask(
        suffstats.genes,
        excluded_genes,
        layout.kernel_group_names,
        kernel_options.get("covariance_between_kernel_groups"),
    )
    if grouped:
        for position, name in enumerate(layout.kernel_group_names):
            counts = np.bincount(
                block_of,
                weights=gene_group_mask[:, position],
                minlength=n_jk_blocks,
            )
            if not counts.sum() or (
                n_jk_blocks > 1 and np.any(counts.sum() - counts == 0)
            ):
                raise ValueError(
                    f"kernel group {name!r} has no retained gene in a fit geometry"
                )
    keep = np.ones(suffstats.n_genes, dtype=bool) if grouped else gene_group_mask[:, 0]
    selected_blocks, annot = block_of[keep], gene_annot[keep]
    gene_kernel_mask = gene_group_mask[:, layout.kernel_groups]
    # Sum the stored moments in place, with excluded genes in no block and
    # each pair moment where its gene retains the groups of both kernels.
    kernel_groups = np.asarray(layout.kernel_groups, dtype=np.intp)
    upper = np.triu_indices(suffstats.n_kernels)
    blocks = fitting.annotation_block_sums(
        suffstats.pair_trace_upper,
        suffstats.trace * gene_kernel_mask,
        suffstats.quadform * gene_kernel_mask,
        gene_annot,
        np.where(keep, block_of, -1),
        n_blocks=n_jk_blocks,
        pair_classes=(
            _group_pair_classes(
                kernel_groups[upper[0]], kernel_groups[upper[1]], gene_group_mask
            ),
            _retained_group_pairs(gene_group_mask),
        ),
    )
    # Only block-level base triangles are expanded for the numerical solver.
    blocks["pt0"] = unpack_symmetric(blocks["pt0"], suffstats.n_kernels)
    blocks["pt1"] = np.moveaxis(
        unpack_symmetric(np.moveaxis(blocks["pt1"], -1, 1), suffstats.n_kernels),
        1,
        -1,
    )
    blocks["ga1"] = np.zeros((n_jk_blocks, annot.shape[1]))
    np.add.at(blocks["ga1"], selected_blocks, annot)
    # For different group supports, ng tracks retained group-gene contributions
    # for block occupancy, not a deduplicated gene count or a reported total.
    blocks["ng"] = np.bincount(
        selected_blocks,
        weights=(gene_group_mask.sum(axis=1) if grouped else gene_group_mask[:, 0])[
            keep
        ],
        minlength=n_jk_blocks,
    )
    blocks["nv"] = np.bincount(
        selected_blocks,
        weights=suffstats.n_variants[keep],
        minlength=n_jk_blocks,
    )
    jk_stats = JKSuffStats(
        blocks=blocks,
        total_het=np.bincount(
            selected_blocks, weights=suffstats.total_het[keep], minlength=n_jk_blocks
        ),
        genes=suffstats.genes,
        layout=layout,
        excluded_genes=excluded_genes,
        n_jk_blocks=n_jk_blocks,
        gene_blocks=block_of,
        sample_size=sample_size,
        gene_annot_names=tuple(gene_annot_names),
        kernel_options=dict(kernel_options),
        maf_trace=_aggregate_maf(
            suffstats.maf_trace,
            layout,
            kernel_options,
            gene_kernel_mask,
            keep,
            annot,
            selected_blocks,
            n_jk_blocks,
        ),
        maf_independent_trace=None
        if suffstats.maf_independent_trace is None
        else fitting.annotation_weighted_sums(
            (
                suffstats.maf_independent_trace
                * gene_kernel_mask[:, layout.independent_indices, None]
            )[keep],
            annot,
            selected_blocks,
            n_jk_blocks,
        )[1],
    )
    return replace(
        jk_stats,
        **_aggregate_extensions(
            suffstats,
            jk_stats,
            gene_annot=gene_annot,
            gene_group_mask=gene_group_mask,
        ),
    )


def _aggregate_extensions(suffstats, base, *, gene_annot, gene_group_mask):
    """Aggregate every compact extension with the parent's exclusions and blocks."""
    from kasm import fitting

    keep = (
        np.ones(suffstats.n_genes, dtype=bool)
        if isinstance(base.excluded_genes, dict)
        else gene_group_mask[:, 0]
    )
    selected_blocks, annot = base.gene_blocks[keep], gene_annot[keep]
    # Whole-gene moments are summed in place, with excluded genes in no block.
    gene_blocks = np.where(keep, base.gene_blocks, -1)
    retained_groups = gene_group_mask.astype(np.uint8)
    retained_pairs = _retained_group_pairs(gene_group_mask)
    result = {"burden_extensions": {}, "covar_extensions": {}}
    for namespace in ("burden", "covar"):
        for name, ext in getattr(suffstats, namespace + "_extensions").items():
            # Masks and moments of the kept genes only.
            gene_kernel_mask = gene_group_mask[:, ext.layout.kernel_groups][keep]
            new_gene_kernel_mask = gene_kernel_mask[:, ext.new_indices]
            # Compact pair rows: with one kernel group, sum the burden and
            # cross columns per block from the grams, and only the diagonal
            # columns gene by gene.
            support = gene_kernel_mask[:, 0]
            from_grams = (
                namespace == "burden"
                and _compact_rows(ext)
                and np.all(gene_kernel_mask == support[:, None])
            )
            pair_rows = (
                ext.pair_trace if from_grams else _full_pair_rows(suffstats, ext)
            )
            # Each pair row entry counts where its gene retains the groups of
            # its added and column kernels.
            groups = np.asarray(ext.layout.kernel_groups, dtype=np.intp)
            new_groups = groups[list(ext.new_indices)]
            column_groups = (
                groups[list(ext.layout.diagonal_indices)] if from_grams else groups
            )
            new_mask = gene_group_mask[:, new_groups]
            sums = fitting.annotation_block_sums(
                pair_rows,
                ext.trace * new_mask,
                ext.quadform * new_mask,
                gene_annot,
                gene_blocks,
                base.n_jk_blocks,
                pair_classes=(
                    _group_pair_classes(
                        new_groups[:, None], column_groups[None, :], gene_group_mask
                    ),
                    retained_pairs,
                ),
            )
            # Block moments with the unweighted then the annotation sums last.
            moments = {
                field: np.concatenate(
                    (sums[key + "0"][..., None], sums[key + "1"]), axis=-1
                )
                for field, key in (
                    ("trace", "tr"),
                    ("quadform", "qf"),
                    ("pair_trace", "pt"),
                )
            }
            if from_grams:
                weights = (
                    np.column_stack((np.ones(len(annot)), annot)) * support[:, None]
                )
                pair = _aggregate_pair_rows(
                    suffstats,
                    ext,
                    keep,
                    weights,
                    selected_blocks,
                    base.n_jk_blocks,
                )
                pair[:, :, list(ext.layout.diagonal_indices)] = moments["pair_trace"]
                moments["pair_trace"] = pair
            keys = (
                ("total_hsq_weights", "annot_hsq_weights")
                if namespace == "burden"
                else COVAR_PROJECTION_KEYS
            )
            weights = {
                key: fitting.annotation_weighted_sums(
                    getattr(ext.payload, key),
                    gene_annot,
                    gene_blocks,
                    base.n_jk_blocks,
                    groups.astype(np.int32),
                    retained_groups,
                )[1]
                for key in keys
            }

            def counts(values):
                return np.bincount(
                    selected_blocks,
                    weights=values[keep] * new_gene_kernel_mask.any(axis=1),
                    minlength=base.n_jk_blocks,
                )

            payload = (
                ExtraEnrichCols(
                    **weights,
                    annot_het=counts(ext.payload.annot_het),
                    column=ext.payload.column,
                )
                if namespace == "burden"
                else CovarPayload(
                    **weights,
                    kernel_group=ext.payload.kernel_group,
                    n_genes=counts(ext.payload.n_genes),
                    n_pairs=counts(ext.payload.n_pairs),
                )
            )
            result[namespace + "_extensions"][name] = ExtSuffStats(
                **moments,
                layout=ext.layout,
                base_to_extended=ext.base_to_extended.copy(),
                payload=payload,
            )
    return result


def _extended_options(base_options, extension):
    if not isinstance(extension.payload, ExtraEnrichCols):
        return base_options
    options = dict(base_options)
    column = extension.payload.column
    if options.get("kernel_groups"):
        options["kernel_groups"] = {
            name: {**config, "burden_cols": [*config["burden_cols"], column]}
            for name, config in options["kernel_groups"].items()
        }
    else:
        options["burden_cols"] = [*(options.get("burden_cols") or ()), column]
    return options


def _select_jk_extension(base, extension):
    """Assemble one solver input, sharing parent metadata and retaining no siblings."""
    blocks = _assemble_jk_blocks(
        base.blocks,
        extension.blocks,
        extension.base_to_extended,
        extension.layout.n_kernels,
    )
    layout = extension.layout
    selected = replace(
        base,
        blocks=blocks,
        layout=layout,
        kernel_options=_extended_options(base.kernel_options, extension),
        maf_trace=None,
        maf_independent_trace=None,
        burden_extensions={},
        covar_extensions={},
    )
    return selected


def _assemble_jk_blocks(base, rows, old, n_kernels):
    """Scatter aggregated old/old moments and new rows into one fitting system."""
    from kasm import fitting

    old = np.asarray(old, dtype=np.intp)
    new = np.setdiff1d(np.arange(n_kernels), old)
    blocks = fitting.empty_annotation_blocks(
        len(base["ng"]), n_kernels, base["ga1"].shape[1]
    )
    # Old kernels in runs of consecutive positions, each pair of runs one
    # slice copy.
    runs = [
        (run[0], run[-1] + 1, old[run[0]], old[run[-1]] + 1)
        for run in np.split(np.arange(len(old)), np.flatnonzero(np.diff(old) != 1) + 1)
    ]
    for key in ("pt0", "pt1"):
        for a0, a1, i0, i1 in runs:
            for b0, b1, j0, j1 in runs:
                blocks[key][:, i0:i1, j0:j1] = base[key][:, a0:a1, b0:b1]
        blocks[key][:, new, :] = rows[key]
        blocks[key][:, :, new] = rows[key].swapaxes(1, 2)
    for key in ("tr0", "tr1", "qf0", "qf1"):
        blocks[key][:, old] = base[key]
        blocks[key][:, new] = rows[key]
    for key in ("ga1", "ng", "nv"):
        blocks[key] = base[key]
    return blocks
