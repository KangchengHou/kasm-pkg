"""Covar extension statistics and effect-covar estimators.

Each named covar kernel is fitted as ``base + one covar kernel``. Its
moments are reduced gene by gene, so no covar kernel-by-covar kernel trace
tensor is retained.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import scipy.sparse as sps

from kasm import fitting


@dataclass(frozen=True)
class GroupPairs:
    """A covar kernel pairing every two variants of a gene that share a group
    and, with ``across``, differ in it, less the pairs in ``minus``. A gene
    in which no variant has a group pairs the variants that ``pairs`` does.

    ``groups`` holds one value per variant: an integer group code, negative
    for none, or a boolean for membership of a single group. ``across`` is
    None or one integer or boolean per variant. ``minus`` and ``pairs`` are
    None or binary, symmetric, zero-diagonal sparse matrices: ``minus`` of
    pairs that the groups pair, ``pairs`` of pairs in genes without group
    members. Its moments cost a pass over the gene's LD and its stored
    pairs, however many pairs the groups hold.
    """

    groups: object
    minus: object = None
    across: object = None
    pairs: object = None


@dataclass(frozen=True)
class WindowPairs:
    """A covar kernel pairing every two variants of a gene that share a group
    and lie within a window of each other, less the pairs in ``minus``.

    ``groups`` holds one value per variant: an integer group code, negative
    for none, or a boolean for membership of a single group. ``position``
    holds one number per variant, finite for the group members. Two members
    at positions ``p <= q`` pair when ``low <= q - p < high``, with ``high``
    taken at ``p``: ``low`` is a finite nonnegative number, and ``high`` a
    number or one per variant, at least ``low`` for the members and possibly
    infinite, such that ``position + high`` does not decrease with position
    along a group. A member whose ``high`` is ``low`` pairs with no member
    at a larger position, and two members at one position pair when ``low``
    is 0 and ``high`` exceeds 0 at both. ``minus`` is None or a binary,
    symmetric, zero-diagonal sparse
    matrix of pairs that the window pairs. Its moments cost a pass over the
    gene's members, its LD and its minus pairs, however many pairs the
    window holds.
    """

    groups: object
    position: object
    low: float = 0.0
    high: object = np.inf
    minus: object = None


@dataclass(frozen=True)
class CovarResult:
    """Additive covariance moments for one caller-selected pair set.

    Self/kernel readouts contain (covariance, variance); cross-group readouts
    contain only covariance. ``point`` has shape (n_moments,) and ``jk``
    has shape (n_blocks, n_moments), with n_moments equal to 1 or 2.
    The caller owns covar kernel identity.
    """

    point: np.ndarray
    jk: np.ndarray
    n_genes: int
    n_pairs: int

    def __post_init__(self):
        if (
            self.point.shape not in ((1,), (2,))
            or self.jk.ndim != 2
            or self.jk.shape[1:] != self.point.shape
        ):
            raise ValueError("point/jk must contain one or two aligned covar moments")
        if not np.isfinite(self.point).all() or not np.isfinite(self.jk).all():
            raise ValueError("point/jk moments must be finite")

    def save(self, path) -> None:
        np.savez(
            path,
            point=self.point,
            jk=self.jk,
            n_genes=self.n_genes,
            n_pairs=self.n_pairs,
        )

    @classmethod
    def load(cls, path) -> CovarResult:
        with np.load(path, allow_pickle=False) as stored:
            return cls(
                point=stored["point"],
                jk=stored["jk"],
                n_genes=int(stored["n_genes"]),
                n_pairs=int(stored["n_pairs"]),
            )


class _Kernel(NamedTuple):
    """One covar kernel over all the dataset's variants: its pairs, as a
    CSR triple (indptr, indices, data) with columns over all variants or as
    each gene's CSR triple, None for none, with gene-local columns, and for
    a GroupPairs or WindowPairs its minus pairs likewise, whether each gene
    has group members, each variant's group within its gene, -1 for none,
    with ``across`` its subgroup, and for a WindowPairs each variant's
    position (any value off the members) and its low and high, each one
    number or one per variant. A grouped gene's kernel is its groups' (or
    window's) pairs less its minus pairs, and any other gene's its pairs.
    Kernels made from the same groups or positions share these arrays."""

    pairs: object
    minus: object = None
    grouped: np.ndarray | None = None
    group: np.ndarray | None = None
    subgroup: np.ndarray | None = None
    position: np.ndarray | None = None
    low: object = None
    high: object = None


def _named_kernels(kernel_group, produced, option):
    """The kernels a function returned, under their qualified names."""
    if not isinstance(produced, Mapping) or not produced:
        raise ValueError(
            f"{option} must return a non-empty mapping of names to sparse "
            "matrices, GroupPairs or WindowPairs"
        )
    named = {}
    for local_name, kernel in produced.items():
        if not isinstance(local_name, str) or not local_name or ":" in local_name:
            raise ValueError(
                "covar kernel names must be non-empty and cannot contain ':'"
            )
        named[f"{kernel_group}:{local_name}"] = kernel
    return named


def _variant_values(values, size, field, name, gene=None):
    values = np.asarray(values)
    where = "" if gene is None else f" for {gene!r}"
    if values.shape != (size,):
        raise ValueError(
            f"covar kernel {name!r}{where} has {field} of shape {values.shape}, "
            f"expected {(size,)}"
        )
    if values.dtype != bool and not np.issubdtype(values.dtype, np.integer):
        raise ValueError(
            f"covar kernel {name!r}{where} must have integer or boolean {field}"
        )
    return values


def _csr(matrix, size, name, gene=None):
    """A sparse matrix's CSR triple, converting other layouts once."""
    if not (sps.issparse(matrix) and matrix.format == "csr"):
        matrix = sps.csr_matrix(matrix, dtype=float)
    if matrix.shape != (size, size):
        where = "" if gene is None else f" for {gene!r}"
        raise ValueError(
            f"covar kernel {name!r}{where} has shape {matrix.shape}, "
            f"expected {(size, size)}"
        )
    return matrix.indptr, matrix.indices, np.asarray(matrix.data, dtype=float)


def _ranks_in_gene(gene, key):
    """Dense ranks from 0 of the rows' keys within each gene, in key order."""
    order = np.lexsort((key, gene))
    gene, key = gene[order], key[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = gene[1:] != gene[:-1]
    new = first.copy()
    new[1:] |= key[1:] != key[:-1]
    rank = np.cumsum(new) - 1
    ranks = np.empty(len(order), dtype=np.int32)
    ranks[order] = rank - np.maximum.accumulate(np.where(first, rank, 0))
    return ranks


def _gene_codes(codes, sizes):
    """Codes, negative for none, as int32 with -1 for none and every code
    below its gene's size: a gene's codes are kept when they all are, else
    ranked in order."""
    if len(sizes) and codes.max(initial=-1) < sizes.min():
        return np.maximum(codes, -1).astype(np.int32)
    out = np.full(len(codes), -1, dtype=np.int32)
    rows = np.flatnonzero(codes >= 0)
    gene = np.searchsorted(np.cumsum(sizes), rows, side="right")
    codes = codes[rows]
    ranked = np.zeros(len(sizes), dtype=bool)
    ranked[gene[codes >= sizes[gene]]] = True
    ranked = ranked[gene]
    out[rows[~ranked]] = codes[~ranked]
    if ranked.any():
        out[rows[ranked]] = _ranks_in_gene(gene[ranked], codes[ranked])
    return out


def _subgroup_codes(group, across, rows, sizes):
    """Codes for the (group, across) pairs of the given rows, in that order
    within each gene, -1 elsewhere."""
    across = across[rows]
    low, high = int(across.min(initial=0)), int(across.max(initial=0))
    if high - low >= len(across):
        across = np.unique(across, return_inverse=True)[1]
        low, high = 0, int(across.max(initial=0))
    key = np.full(len(group), -1, dtype=np.int64)
    key[rows] = group[rows].astype(np.int64) * (high - low + 1) + (across - low)
    return _gene_codes(key, sizes)


def _group_arrays(groups, across, split, gene_offset):
    """Whether each gene has group members, each variant's group within its
    gene and with ``across`` its subgroup, from ``groups`` (int64 codes,
    negative for none), ``across`` (int64) or None, and ``split`` the rows
    whose gene has ``across``, None for all."""
    sizes = np.diff(gene_offset)
    group = _gene_codes(groups, sizes)
    members = group >= 0
    grouped = np.logical_or.reduceat(members, gene_offset[:-1]).astype(np.uint8)
    subgroup = None
    if across is not None:
        rows = members if split is None else members & split
        subgroup = _subgroup_codes(group, across, rows, sizes)
    return grouped, group, subgroup


class _Shared:
    """Arrays made once for each source object they come from, so that
    kernels built from the same groups or positions share them."""

    def __init__(self):
        self._made = {}

    def __call__(self, kind, sources, make):
        key = (kind, *map(id, sources))
        made = self._made.get(key)
        if made is None or any(a is not b for a, b in zip(made[0], sources)):
            made = self._made[key] = (sources, make())
        return made[1]


def _group_parts(kernel, size, name, gene=None):
    """A GroupPairs' groups as int64 codes, negative for none, and its
    across values as int64 or None."""
    groups = _variant_values(kernel.groups, size, "groups", name, gene)
    groups = np.where(groups, 0, -1) if groups.dtype == bool else groups
    across = None
    if kernel.across is not None:
        across = _variant_values(kernel.across, size, "across", name, gene)
    return groups.astype(np.int64), None if across is None else across.astype(np.int64)


def _window_parts(kernel, size, name, gene=None):
    """A WindowPairs' groups as int64 codes, negative for none, its
    positions as float64 and its low and high, checked: a float, and a
    float or float64 per variant."""
    groups = _variant_values(kernel.groups, size, "groups", name, gene)
    groups = (np.where(groups, 0, -1) if groups.dtype == bool else groups).astype(
        np.int64, copy=False
    )
    members = groups >= 0
    where = "" if gene is None else f" for {gene!r}"

    def numbers(values, field):
        values = np.asarray(values)
        if values.dtype == bool or values.dtype.kind not in "iuf":
            raise ValueError(f"covar kernel {name!r}{where} must have numeric {field}")
        return values.astype(float, copy=False)

    position = np.ascontiguousarray(numbers(kernel.position, "position"))
    if position.shape != (size,):
        raise ValueError(
            f"covar kernel {name!r}{where} has position of shape {position.shape}, "
            f"expected {(size,)}"
        )
    low = numbers(kernel.low, "low")
    if low.shape != () or not np.isfinite(low) or low < 0:
        raise ValueError(
            f"covar kernel {name!r}{where} must have a finite nonnegative low"
        )
    high = numbers(kernel.high, "high")
    if high.shape not in ((), (size,)):
        raise ValueError(
            f"covar kernel {name!r}{where} has high of shape {high.shape}, "
            f"expected () or {(size,)}"
        )
    if not np.isfinite(position).all(where=members):
        raise ValueError(
            f"covar kernel {name!r}{where} must have finite positions for its members"
        )
    if not (high >= low).all(where=members if high.ndim else members.any()):
        raise ValueError(
            f"covar kernel {name!r}{where} must have high at least low for its members"
        )
    return groups, position, float(low), float(high) if high.ndim == 0 else high


def _dataset_kernel(name, kernel, gene_offset, shared):
    """One kernel that a dataset function returned, over all variants, its
    arrays from the same sources shared with other kernels'."""
    n = int(gene_offset[-1])
    if isinstance(kernel, WindowPairs):
        groups, position, low, high = _window_parts(kernel, n, name)
        minus = None if kernel.minus is None else _csr(kernel.minus, n, name)
        arrays = shared(
            "groups",
            (kernel.groups, None),
            lambda: _group_arrays(groups, None, None, gene_offset),
        )
        position = shared("position", (kernel.position,), lambda: position)
        if not isinstance(high, float):
            high = shared("high", (kernel.high,), lambda: high)
        return _Kernel(None, minus, *arrays, position, low, high)
    if not isinstance(kernel, GroupPairs):
        return _Kernel(_csr(kernel, n, name))
    groups, across = _group_parts(kernel, n, name)
    minus, pairs = (
        None if matrix is None else _csr(matrix, n, name)
        for matrix in (kernel.minus, kernel.pairs)
    )
    arrays = shared(
        "groups",
        (kernel.groups, kernel.across),
        lambda: _group_arrays(groups, across, None, gene_offset),
    )
    return _Kernel(pairs, minus, *arrays)


def _stacked_csr(parts, gene_offset):
    """Consecutive genes' CSR triples with gene-local columns, None for
    none, as one over their rows with columns counted as gene_offset
    counts rows."""
    first = int(gene_offset[0])
    counts = np.zeros(int(gene_offset[-1]) - first, dtype=np.int64)
    indices, data = [], []
    for start, part in zip(gene_offset, parts):
        if part is None:
            continue
        indptr, gene_indices, values = part
        stored = int(indptr[-1])
        counts[start - first : start - first + len(indptr) - 1] = np.diff(indptr)
        indices.append(gene_indices[:stored].astype(np.int64) + start)
        data.append(values[:stored])
    indptr = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    if not indices:
        return indptr, np.empty(0, dtype=np.int64), np.empty(0)
    return indptr, np.concatenate(indices), np.concatenate(data)


def _gene_kernels(dataset, kernel_group, function, gene_offset):
    """Every kernel that a per-gene function returns, over all variants,
    its pairs kept per gene."""
    names = parts = None
    for gene, start in zip(dataset.genes, gene_offset):
        frame = dataset.variant_df(gene)
        size = len(frame)
        produced = _named_kernels(
            kernel_group, function(frame.clone()), "extra_covar_kernel_fun"
        )
        if names is None:
            names = list(produced)
            parts = {name: [] for name in names}
        elif list(produced) != names:
            raise ValueError(
                "extra_covar_kernel_fun must return the same kernel names in the "
                "same order for every gene"
            )
        for name, kernel in produced.items():
            window = None
            if isinstance(kernel, WindowPairs):
                groups, *window = _window_parts(kernel, size, name, gene)
                across = pairs = None
                minus = (
                    None
                    if kernel.minus is None
                    else _csr(kernel.minus, size, name, gene)
                )
            elif isinstance(kernel, GroupPairs):
                groups, across = _group_parts(kernel, size, name, gene)
                minus, pairs = (
                    None if matrix is None else _csr(matrix, size, name, gene)
                    for matrix in (kernel.minus, kernel.pairs)
                )
            else:
                groups = across = minus = None
                pairs = _csr(kernel, size, name, gene)
            parts[name].append((start, size, groups, across, minus, pairs, window))
    kernels = {}
    n = int(gene_offset[-1])
    for name in names:
        gene_parts = parts.pop(name)
        groups = across = split = window = None
        kinds = set()
        for start, size, gene_groups, gene_across, _, _, gene_window in gene_parts:
            if gene_groups is None:
                continue
            kinds.add(gene_window is None)
            if groups is None:
                groups = np.full(n, -1, dtype=np.int64)
            groups[start : start + size] = gene_groups
            if gene_across is not None:
                if across is None:
                    across = np.zeros(n, dtype=np.int64)
                    split = np.zeros(n, dtype=bool)
                across[start : start + size] = gene_across
                split[start : start + size] = True
            if gene_window is not None:
                # Positions, lows and highs, one per variant.
                if window is None:
                    window = [np.zeros(n) for _ in gene_window]
                for values, gene_values in zip(window, gene_window, strict=True):
                    values[start : start + size] = gene_values
        if len(kinds) > 1:
            raise ValueError(
                f"covar kernel {name!r} cannot be a GroupPairs for some genes and "
                "a WindowPairs for others"
            )
        minus = [part[4] for part in gene_parts]
        pairs = [part[5] for part in gene_parts]
        kernels[name] = (
            _Kernel(pairs)
            if groups is None
            else _Kernel(
                pairs,
                minus,
                *_group_arrays(groups, across, split, gene_offset),
                *(window or ()),
            )
        )
    return kernels


def _covar_kernels(model):
    """Every covar kernel over all the dataset's variants, from the caller's
    functions: the kernel names, their kernel groups and their _Kernel
    arrays. A dataset function is called once; a per-gene function once per
    gene. The entries are checked later, for many genes at once."""
    if model.options.within_gene_group_col is not None:
        raise ValueError(
            "covar kernel functions cannot be combined with within_gene_group_col"
        )
    dataset = model.dataset
    gene_offset = np.asarray(
        [0, *(dataset.gene_slice(gene).stop for gene in dataset.genes)], dtype=np.int64
    )
    names, groups, kernels = [], [], []
    builders = model.options.extra_covar_kernel_functions()
    for kernel_group, function, per_gene in builders:
        if per_gene:
            produced = _gene_kernels(dataset, kernel_group, function, gene_offset)
        else:
            named = _named_kernels(
                kernel_group,
                function(dataset.variant_df()),
                "extra_covar_dataset_kernel_fun",
            )
            shared = _Shared()
            produced = {
                name: _dataset_kernel(name, kernel, gene_offset, shared)
                for name, kernel in named.items()
            }
        for name, kernel in produced.items():
            names.append(name)
            groups.append(kernel_group)
            kernels.append(kernel)
    if not names:
        raise ValueError("no covar kernel function is configured")
    return tuple(names), tuple(groups), kernels


_KERNEL_FAILURES = {
    1: "has columns outside its gene",
    2: "must be finite",
    3: "must be nonnegative",
    4: "must be binary",
    5: "must have zero diagonal",
    6: "must be symmetric",
    7: "has entries outside its kernel group support",
    8: "has minus pairs that its groups do not pair",
    9: "has pairs in a gene with group members",
    10: "has minus pairs that its window does not pair",
    11: "must have position + high nondecreasing in position within a group",
}


def _checked_covar_kernels(name, kernel, gene_offset, g0, g1, genes, support):
    """Check one covar kernel over genes g0 .. g1 - 1 and canonicalize it.

    gene_offset holds every gene's first row, support each of the genes'
    rows' kernel group support. Every kernel must be binary and symmetric
    with a zero diagonal, inside its gene and its support; a GroupPairs' or
    WindowPairs' members must be supported, its minus pairs among its pairs
    and its pairs in genes without members, and a WindowPairs' position +
    high must not decrease with position along a group. Returns the row
    pointer over the genes' rows and each stored entry's gene-local column,
    with each row sorted and duplicates summed, then the genes' grouped
    flags and their rows' groups, both None without groups, subgroups, None
    without ``across``, and for a WindowPairs the rows' position, start and
    reach and each grouped gene's members in window order, as
    _core.covar_moments takes them, else None.
    """
    from kasm import _core

    r0, r1 = int(gene_offset[g0]), int(gene_offset[g1])
    rows = slice(r0, r1)

    def chunk(pairs):
        if pairs is None:
            return (
                np.zeros(r1 - r0 + 1, dtype=np.int64),
                np.empty(0, np.int64),
                np.empty(0),
            )
        if isinstance(pairs, list):
            return _stacked_csr(pairs[g0:g1], gene_offset[g0 : g1 + 1])
        indptr, indices, data = pairs
        return indptr[r0 : r1 + 1], indices, data

    grouped = None if kernel.grouped is None else kernel.grouped[g0:g1]
    group, subgroup, position = (
        None if values is None else values[rows]
        for values in (kernel.group, kernel.subgroup, kernel.position)
    )
    start = reach = None
    if position is not None:
        start, reach = (
            position + (end if np.ndim(end) == 0 else end[rows])
            for end in (kernel.low, kernel.high)
        )
    indptr, indices, order, failure, row = _core.covar_kernel_pattern(
        gene_offset[g0 : g1 + 1] - r0,
        chunk(kernel.pairs),
        r0,
        np.ascontiguousarray(support[rows], dtype=np.uint8),
        None if grouped is None else chunk(kernel.minus),
        grouped,
        group,
        subgroup,
        position,
        start,
        reach,
    )
    if failure:
        gene = genes[np.searchsorted(gene_offset, r0 + row, side="right") - 1]
        raise ValueError(
            f"covar kernel {name!r} for {gene!r} {_KERNEL_FAILURES[failure]}"
        )
    window = None if order is None else (position, start, reach, order)
    return indptr, indices, grouped, group, subgroup, window


# ---------------------------------------------------------------------------
# Kernel-group covariance moments
# ---------------------------------------------------------------------------


def _group_projection(model, group_col, group_col2):
    """Compute selected additive moments directly, without pair matrices.

    Every gene's moments come from per-gene sums over its indicated variants,
    formed for all genes at once from those variants' rows alone.
    """
    is_self = group_col == group_col2
    layout = model.layout
    frame = model.dataset.variant_df()
    masks = {}
    for column in dict.fromkeys((group_col, group_col2)):
        if column not in frame.columns:
            raise ValueError(f"unknown covariance indicator column: {column!r}")
        values = frame[column].to_numpy()
        if frame[column].null_count() or not np.isin(values, [0, 1]).all():
            raise ValueError(
                f"covariance indicator {column!r} must contain only non-null 0/1 values"
            )
        masks[column] = values.astype(bool)
    ma, mb = masks[group_col], masks[group_col2]
    if not is_self and (ma & mb).any():
        raise ValueError("cross-covariance indicator columns must not overlap")

    sizes = np.fromiter(
        model.dataset.variants_per_gene.values(), dtype=np.intp, count=len(model.genes)
    )
    starts = np.cumsum(sizes) - sizes

    def indicated(mask):
        """The indicated rows, each gene's count of them, and a function
        summing values on those rows by gene."""
        rows = np.flatnonzero(mask)
        first = np.searchsorted(rows, starts)
        counts = np.diff(first, append=len(rows))
        occupied = counts > 0

        def per_gene(values):
            sums = np.zeros((len(starts), *values.shape[1:]))
            if rows.size:
                sums[occupied] = np.add.reduceat(values, first[occupied], axis=0)
            return sums

        return rows, counts, per_gene

    rows_a, na, per_gene = indicated(ma)
    rows_b, nb, per_gene_b = (rows_a, na, per_gene) if is_self else indicated(mb)
    pairs = na * (na - 1) // 2 if is_self else na * nb
    has_pairs = pairs > 0
    table = np.zeros((len(starts), layout.n_kernels, 2 if is_self else 1))
    burden = model._design(layout.burden_indices, None, rows_a)
    sum_a = per_gene(burden)
    sum_b = (
        sum_a
        if is_self
        else per_gene_b(model._design(layout.burden_indices, None, rows_b))
    )
    if is_self:
        cov_denominator = (na * (na - 1)).astype(float)
    else:
        cov_denominator = (2 * na * nb).astype(float)
    for kernel, left, right in (
        *((index, p, p) for p, index in enumerate(layout.burden_indices)),
        *(
            (index, left, right)
            for (left, right), index in zip(layout.cross_pairs, layout.cross_indices)
        ),
    ):
        factor = 2.0 if kernel in layout.cross_indices else 1.0
        if is_self:
            product = per_gene(burden[:, left] * burden[:, right])
            covariance = sum_a[:, left] * sum_a[:, right] - product
            np.divide(product, na, out=table[:, kernel, 1], where=has_pairs)
            table[:, kernel, 1] *= factor
        else:
            covariance = (
                sum_a[:, left] * sum_b[:, right] + sum_a[:, right] * sum_b[:, left]
            )
        np.divide(covariance, cov_denominator, out=table[:, kernel, 0], where=has_pairs)
        table[:, kernel, 0] *= factor
    if is_self:
        independent = model._design(layout.independent_indices, None, rows_a)
        for position, index in enumerate(layout.independent_indices):
            np.divide(
                per_gene(independent[:, position]),
                na,
                out=table[:, index, 1],
                where=has_pairs,
            )
    return table, pairs.astype(np.int64)


def compute_random_covar(
    model,
    fit,
    *,
    group_col: str | None = None,
    group_col1: str | None = None,
    group_col2: str | None = None,
    include_genes=None,
) -> CovarResult:
    """Project one baseline random fit on selected all-pairs indicator support.

    group_col selects self pairs (>=2 variants); group_col1/group_col2 select cross pairs with >=1
    variant at each endpoint. Self returns covariance and variance; cross returns
    only covariance. The caller owns normalization and matching support across
    calls. include_genes optionally restricts reporting to a
    common support without refitting. Uses the fit's exact point/JK coefficients
    and block labels. Overdispersion is sampling noise and contributes zero.
    """
    if model.options.within_gene_group_col is not None:
        raise ValueError(
            "covariance projection does not support within_gene_group_col "
            "(including exon burden groups)"
        )
    if group_col is not None:
        if group_col1 is not None or group_col2 is not None:
            raise ValueError(
                "use group_col for self or group_col1 and group_col2 for cross, not both"
            )
        group_col2 = group_col
    else:
        if group_col1 is None or group_col2 is None:
            raise ValueError(
                "provide group_col for self or both group_col1 and group_col2 for cross"
            )
        if group_col1 == group_col2:
            raise ValueError("use group_col for a self readout")
        group_col = group_col1
    if tuple(fit.kernel_labels) != tuple(
        kernel.label for kernel in model.layout.kernel_ids
    ):
        raise ValueError(
            "covariance projection requires a baseline fit, without an added extension"
        )
    genes = list(model.genes)
    if fit.gene_blocks is None:
        raise ValueError("projection requires fit gene blocks")
    block_of, _, _ = fitting.jackknife_blocks(genes, fit.gene_blocks, fit.n_jk_blocks)
    from kasm.suffstats import _get_gene_group_mask

    kernel_groups = np.asarray(fit.kernel_groups, dtype=np.intp)
    projection, pair_counts = _group_projection(model, group_col, group_col2)
    gene_group_mask = _get_gene_group_mask(
        genes,
        fit.excluded_genes,
        fit.kernel_group_names or (None,),
        fit.kernel_options.get("covariance_between_kernel_groups"),
    )
    keep = (pair_counts > 0) & gene_group_mask.any(axis=1)
    if include_genes is not None:
        include_genes = set(include_genes)
        if unknown := include_genes - set(genes):
            raise ValueError(f"unknown projection genes: {sorted(unknown)}")
        keep &= np.asarray([gene in include_genes for gene in genes])
    if not keep.any():
        raise ValueError("no eligible genes for the requested covariance readout")
    annot = model.gene_annot_matrix()
    heritable = np.flatnonzero(np.isin(fit.kernel_labels, fit.heritable_labels))
    groups = kernel_groups[heritable]
    # Each block's kept genes, summed against every gene annotation, so the
    # point is the total and a replicate is the total less its block.
    weighted = projection[:, heritable] * gene_group_mask[:, groups, None]
    n_blocks = fit.n_jk_blocks
    sums = np.empty((n_blocks, annot.shape[1], weighted[0].size))
    for block in range(n_blocks):
        rows = np.flatnonzero(keep & (block_of == block))
        sums[block] = annot[rows].T @ weighted[rows].reshape(len(rows), sums.shape[2])
    sums = sums.reshape(n_blocks, annot.shape[1], *weighted.shape[1:])
    total = sums.sum(axis=0)
    delete = total[None] if n_blocks == 1 else total - sums
    point = np.einsum(
        "ak,k,aks->s",
        np.asarray(fit.gene_coef, dtype=float)[:, groups],
        np.asarray(fit.kernel_coef, dtype=float)[heritable],
        total,
    )
    jk = np.einsum(
        "bak,bk,baks->bs",
        np.asarray(fit.gene_coef_jk, dtype=float)[:, :, groups],
        np.asarray(fit.kernel_coef_jk, dtype=float)[:, heritable],
        delete,
    )
    return CovarResult(point, jk, int(keep.sum()), int(pair_counts[keep].sum()))


def _project_covar_fit(stats, fit, extension):
    """Project additive moments from one full augmented fit."""
    n_blocks = stats.n_jk_blocks

    labels = extension.kernel_labels
    positions = [labels.index(label) for label in fit.kernel_labels]
    scales = np.ones((len(stats.gene_annot_names), len(fit.kernel_groups)))
    heritable = np.isin(fit.kernel_labels, fit.heritable_labels)
    scales[:, heritable] = fit.gene_coef[:, fit.kernel_groups[heritable]]

    def contract(key):
        weights = getattr(extension.payload, key)[:, positions]
        total = weights.sum(axis=0)
        value = np.einsum("ka,ak,k->", total, scales, fit.kernel_coef)
        delete = total[None] if n_blocks == 1 else total - weights
        replicates = np.einsum("bka,ak,bk->b", delete, scales, fit.kernel_coef_jk)
        return value, replicates

    values = [
        contract("numerator_weights"),
        contract("denominator_weights"),
    ]
    n_pairs = float(extension.payload.n_pairs.sum())
    if not n_pairs.is_integer():
        raise ValueError("aggregated covar pair count must be integral")
    return CovarResult(
        point=np.asarray([value[0] for value in values]),
        jk=np.stack([value[1] for value in values], axis=-1),
        n_genes=int(extension.payload.n_genes.sum()),
        n_pairs=int(n_pairs),
    )
