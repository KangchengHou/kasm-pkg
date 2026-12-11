"""Covar extension statistics and effect-covar estimators.

Each named covar kernel is fitted as ``base + one covar kernel``. The
callable's kernels therefore live only for one gene and are reduced
immediately; no covar kernel-by-covar kernel trace tensor is retained.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sps

from kasm import fitting


@dataclass(frozen=True)
class GroupPairs:
    """A covar kernel pairing every two variants of a gene that share a group
    and, with ``across``, differ in it, less the pairs in ``minus``.

    ``groups`` holds one value per variant of the gene: an integer group
    code, negative for none, or a boolean for membership of a single group.
    ``across`` is None or one integer or boolean per variant. ``minus`` is
    None or a binary, symmetric, zero-diagonal sparse matrix of pairs that
    the groups pair. Its moments cost a pass over the gene's LD and
    ``minus``, however many pairs the groups hold.
    """

    groups: object
    minus: object = None
    across: object = None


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


def _produce_covar_kernels(model, frame):
    names, kernel_groups, kernels = [], [], []
    for kernel_group, function in model.options.extra_covar_kernel_functions():
        produced = function(frame.clone())
        if not isinstance(produced, Mapping) or not produced:
            raise ValueError(
                "extra_covar_kernel_fun must return a non-empty mapping of names "
                "to sparse matrices or GroupPairs"
            )
        for local_name, kernel in produced.items():
            if not isinstance(local_name, str) or not local_name or ":" in local_name:
                raise ValueError(
                    "covar kernel names must be non-empty and cannot contain ':'"
                )
            names.append(f"{kernel_group}:{local_name}")
            kernel_groups.append(kernel_group)
            kernels.append(kernel)
    if not names:
        raise ValueError("no extra_covar_kernel_fun is configured")
    if len(set(names)) != len(names):
        raise ValueError("covar kernel names must be unique")
    return tuple(names), tuple(kernel_groups), kernels


def _variant_values(values, size, field, name, gene):
    values = np.asarray(values)
    if values.shape != (size,):
        raise ValueError(
            f"covar kernel {name!r} for {gene!r} has {field} of shape "
            f"{values.shape}, expected {(size,)}"
        )
    if values.dtype != bool and not np.issubdtype(values.dtype, np.integer):
        raise ValueError(
            f"covar kernel {name!r} for {gene!r} must have integer or boolean {field}"
        )
    return values


def _compact_codes(codes, size):
    """Codes, negative for none, as int32 with -1 for none and every code
    below ``size``: kept as they are when they are, else relabelled in order."""
    members = codes >= 0
    if members.any() and codes.max() >= size:
        codes = codes.copy()
        codes[members] = np.unique(codes[members], return_inverse=True)[1]
    return np.where(members, codes, -1).astype(np.int32)


def _group_codes(kernel, size, name, gene):
    """A GroupPairs' groups as codes below the gene's size, -1 for none, and
    with ``across`` its subgroups: a code for each group and ``across``
    value among the members, else None."""
    groups = _variant_values(kernel.groups, size, "groups", name, gene)
    group = _compact_codes(
        np.where(groups, 0, -1) if groups.dtype == bool else groups, size
    )
    if kernel.across is None:
        return group, None
    across = _variant_values(kernel.across, size, "across", name, gene)
    members = group >= 0
    if across.dtype == bool:
        value, width = across.astype(np.int64), 2
    else:
        value = np.zeros(size, dtype=np.int64)
        value[members] = np.unique(across[members], return_inverse=True)[1]
        width = int(value.max(initial=0)) + 1
    key = group.astype(np.int64) * width + value
    return group, _compact_codes(np.where(members, key, -1), size)


def _gene_covar_kernels(model):
    """Every gene's covar kernels from the caller's functions.

    Returns the kernel names, their kernel groups and, for each name, every
    gene's kernel as CSR (indptr, indices, data) arrays in gene order and
    its (group, subgroup) codes, None unless the kernel is a
    :class:`GroupPairs`, whose CSR arrays hold ``minus``. The entries are
    checked later, for many genes at once.
    """
    if model.options.within_gene_group_col is not None:
        raise ValueError(
            "extra_covar_kernel_fun cannot be combined with within_gene_group_col"
        )
    dataset = model.dataset
    names = groups = parts = codes = None
    for gene in dataset.genes:
        frame = dataset.variant_df(gene)
        size = len(frame)
        produced, produced_groups, kernels = _produce_covar_kernels(model, frame)
        if names is None:
            names, groups = produced, produced_groups
            parts = [[] for _ in names]
            codes = [[] for _ in names]
        elif produced != names:
            raise ValueError(
                "extra_covar_kernel_fun must return the same kernel names in the "
                "same order for every gene"
            )
        for name, gene_parts, gene_codes, kernel in zip(
            names, parts, codes, kernels, strict=True
        ):
            group_codes = None
            if isinstance(kernel, GroupPairs):
                group_codes = _group_codes(kernel, size, name, gene)
                kernel = kernel.minus
                if kernel is None:
                    gene_parts.append(_no_pairs(size))
                    gene_codes.append(group_codes)
                    continue
            if not (sps.issparse(kernel) and kernel.format == "csr"):
                kernel = sps.csr_matrix(kernel, dtype=float)
            if kernel.shape != (size, size):
                raise ValueError(
                    f"covar kernel {name!r} for {gene!r} has shape "
                    f"{kernel.shape}, expected {(size, size)}"
                )
            gene_parts.append(
                (kernel.indptr, kernel.indices, np.asarray(kernel.data, dtype=float))
            )
            gene_codes.append(group_codes)
    return names, groups, parts, codes


def _no_pairs(size):
    return (
        np.zeros(size + 1, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty(0),
    )


_KERNEL_FAILURES = {
    1: "has columns outside its gene",
    2: "must be finite",
    3: "must be nonnegative",
    4: "must be binary",
    5: "must have zero diagonal",
    6: "must be symmetric",
    7: "has entries outside its kernel group support",
    8: "has minus pairs that its groups do not pair",
}


def _checked_covar_kernels(name, parts, codes, gene_offset, genes, support):
    """Check one covar kernel over consecutive genes and canonicalize it.

    parts holds each gene's CSR arrays and codes its (group, subgroup)
    codes or None, gene_offset the genes' row offsets from zero and support
    each row's kernel group support. Every kernel must be binary and
    symmetric with a zero diagonal, inside its gene and its support; a
    GroupPairs' members must be supported and its minus pairs among its
    pairs. Returns the row pointer over all rows and each entry's gene-local
    column, with each row sorted and duplicates summed, then the grouped
    genes and every row's group, both None without GroupPairs, and every
    row's subgroup, None without ``across``.
    """
    from kasm import _core

    minus = group = subgroup = None
    if any(gene_codes is not None for gene_codes in codes):
        minus = np.array([gene_codes is not None for gene_codes in codes], np.uint8)
        group = np.full(gene_offset[-1], -1, dtype=np.int32)
        for start, gene_codes in zip(gene_offset, codes):
            if gene_codes is None:
                continue
            gene_group, gene_subgroup = gene_codes
            group[start : start + len(gene_group)] = gene_group
            if gene_subgroup is not None:
                if subgroup is None:
                    subgroup = np.full(gene_offset[-1], -1, dtype=np.int32)
                subgroup[start : start + len(gene_subgroup)] = gene_subgroup
    indptr, indices, failure, row = _core.covar_kernel_pattern(
        gene_offset,
        parts,
        np.ascontiguousarray(support, dtype=np.uint8),
        minus,
        group,
        subgroup,
    )
    if failure:
        gene = genes[np.searchsorted(gene_offset, row, side="right") - 1]
        raise ValueError(
            f"covar kernel {name!r} for {gene!r} {_KERNEL_FAILURES[failure]}"
        )
    return indptr, indices, minus, group, subgroup


# ---------------------------------------------------------------------------
# Kernel-group covariance moments
# ---------------------------------------------------------------------------


def _group_projection(model, group_col, group_col2):
    """Compute selected additive moments directly, without pair matrices.

    Every gene's moments come from per-gene sums over its indicated variants,
    formed for all genes at once.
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

    def per_gene(values):
        return np.add.reduceat(values, starts, axis=0)

    na = per_gene(ma.astype(np.int64))
    nb = per_gene(mb.astype(np.int64))
    pairs = na * (na - 1) // 2 if is_self else na * nb
    has_pairs = pairs > 0
    table = np.zeros((len(starts), layout.n_kernels, 2 if is_self else 1))
    burden = model.burden_wgts()
    sum_a = per_gene(burden * ma[:, None])
    sum_b = sum_a if is_self else per_gene(burden * mb[:, None])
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
            product = per_gene(burden[:, left] * burden[:, right] * ma)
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
        diagonal = model.diag_kernel_weights()
        diagonal_position = {
            index: position for position, index in enumerate(layout.diagonal_indices)
        }
        for index in layout.independent_indices:
            column = diagonal[:, diagonal_position[index]]
            np.divide(
                per_gene(column * ma), na, out=table[:, index, 1], where=has_pairs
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

    positions = [extension.kernel_labels.index(label) for label in fit.kernel_labels]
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
