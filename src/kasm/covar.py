"""Covar extension statistics and effect-covar estimators.

Each named covar kernel is fitted as ``base + one covar kernel``. Its
moments are reduced gene by gene, so no covar kernel-by-covar kernel trace
tensor is retained.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sps

from kasm import fitting


def _concordance(moments):
    """Covariance over variance, along the last axis; nan where undefined.

    Between two groups, the variance is the geometric mean of theirs.
    """
    covariance, first, *second = np.moveaxis(moments, -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        variance = np.sqrt(first) * np.sqrt(second[0]) if second else first
        ratio = covariance / variance
    return np.where(np.isfinite(ratio), ratio, np.nan)


@dataclass(frozen=True)
class CovarResult:
    """Additive moments of the effects of one caller-selected pair set.

    ``point`` holds the pairs' covariance, then the variance of their variants'
    effects; pairs between two groups have a variance for each group. ``jk`` has
    a row of these two or three moments for each delete-block replicate. The
    caller owns covar kernel identity.
    """

    point: np.ndarray
    jk: np.ndarray
    n_genes: int
    n_pairs: int

    def __post_init__(self):
        if (
            self.point.shape not in ((2,), (3,))
            or self.jk.ndim != 2
            or self.jk.shape[1:] != self.point.shape
        ):
            raise ValueError("point/jk must contain two or three aligned covar moments")
        if not np.isfinite(self.point).all() or not np.isfinite(self.jk).all():
            raise ValueError("point/jk moments must be finite")

    def concordance(self) -> float:
        """The covariance of the pairs' effects over the variance of the effects,
        or the geometric mean of two groups' variances; nan unless the variances
        are positive."""
        return float(_concordance(self.point)) if min(self.point[1:]) > 0 else np.nan

    def concordance_jk(self) -> np.ndarray:
        """The ratio of each delete-block replicate, also with a negative variance."""
        return _concordance(self.jk)

    def concordance_se(self) -> float:
        """The jackknife standard error of the concordance."""
        return float(fitting.jackknife_se(self.concordance_jk()))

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


def _listed_pairs(matrix, n):
    """A matrix of pairs of ``n`` variants as sorted sparse rows without zeros."""
    if np.shape(matrix) != (n, n):
        raise ValueError(f"has shape {np.shape(matrix)}, expected {(n, n)}")
    matrix = sps.csr_matrix(matrix)
    if not matrix.has_canonical_format or (matrix.data != 1).any():
        matrix = matrix.copy()
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        if (matrix.data != 1).any():
            raise ValueError("must be binary")
    return matrix


_ARRAY_KEYS = {"groups", "position", "low", "high", "exclude"}


def _checked_kernel(kernel, n):
    """A caller's kernel of ``n`` variants: a matrix as its ``listed`` pairs, a
    dictionary with every array, and its ``exclude`` as ``listed``. Raises ValueError
    with what is wrong with the kernel."""
    if not isinstance(kernel, Mapping):
        return {"listed": _listed_pairs(kernel, n)}
    if "groups" not in kernel or not kernel.keys() <= _ARRAY_KEYS:
        raise ValueError(
            "must have groups, and may have position, low, high and exclude; it has "
            f"{sorted(kernel)}"
        )
    checked = {
        "groups": np.asarray(kernel["groups"]),
        "position": np.asarray(kernel.get("position", 0.0)),
        "low": float(kernel.get("low", 0.0)),
        "high": np.asarray(kernel.get("high", np.inf)),
    }
    if checked["groups"].dtype.kind not in "biu":
        raise ValueError("must have integer or Boolean groups")
    if checked["groups"].shape != (n,) or any(
        checked[key].shape not in ((), (n,)) for key in ("position", "high")
    ):
        raise ValueError(
            "must have one group and position, and at most one high, per variant"
        )
    if kernel.get("exclude") is not None:
        checked["listed"] = _listed_pairs(kernel["exclude"], n)
    return checked


def _covar_kernels(model):
    """Every covar kernel from the caller's functions, checked, by its qualified
    name, with its kernel group."""
    frame, kernels = model.dataset.variant_df(), {}
    for group, function in model.options.extra_covar_kernel_functions():
        produced = function(frame)
        if not isinstance(produced, Mapping) or not produced:
            raise ValueError(
                "extra_covar_kernel_fun must return a non-empty mapping of names to "
                "kernels"
            )
        for name, kernel in produced.items():
            if not isinstance(name, str) or not name or ":" in name:
                raise ValueError(
                    "covar kernel names must be non-empty and cannot contain ':'"
                )
            name = f"{group}:{name}"
            try:
                kernels[name] = group, _checked_kernel(kernel, len(frame))
            except ValueError as error:
                raise ValueError(f"covar kernel {name!r} {error}") from None
    return kernels


def _kernel_rows(kernel, rows):
    """The arrays that ``_core.covar_moments`` takes of a checked kernel, for the
    variants ``rows`` of some genes."""
    n = rows.stop - rows.start
    out = {"listed_only": "groups" not in kernel}
    if "groups" in kernel:
        groups = kernel["groups"][rows]
        # A Boolean group is code 0 for its members, -1 for the others.
        out["group"] = groups.astype(np.int64) - (groups.dtype == bool)
        out["low"] = kernel["low"]
        for key in ("position", "high"):
            out[key] = np.broadcast_to(kernel[key], len(kernel["groups"]))[rows].astype(
                float, order="C"
            )
    if "listed" in kernel:
        listed = kernel["listed"]
        ptr = listed.indptr[rows.start : rows.stop + 1].astype(np.int64)
        out["listed"] = (listed.indices[ptr[0] : ptr[-1]] - rows.start).astype(np.int32)
        out["listed_ptr"] = ptr - ptr[0]
    else:
        out["listed"] = np.empty(0, dtype=np.int32)
        out["listed_ptr"] = np.zeros(n + 1, dtype=np.int64)
    return out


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

    groups = [indicated(mask) for mask in masks.values()]
    designs = [
        model._design(layout.burden_indices, None, rows) for rows, _, _ in groups
    ]
    sums = [per_gene(design) for (_, _, per_gene), design in zip(groups, designs)]
    na, nb = groups[0][1], groups[-1][1]
    pairs = na * (na - 1) // 2 if is_self else na * nb
    has_pairs = pairs > 0
    # The covariance of the pairs, then the variance in each group.
    table = np.zeros((len(starts), layout.n_kernels, 1 + len(groups)))
    for kernel, left, right in (
        *((index, p, p) for p, index in enumerate(layout.burden_indices)),
        *(
            (index, left, right)
            for (left, right), index in zip(layout.cross_pairs, layout.cross_indices)
        ),
    ):
        # Summed over the pairs in both orders.
        covariance = (
            sums[0][:, left] * sums[-1][:, right]
            + sums[0][:, right] * sums[-1][:, left]
        )
        for moment, ((_, counts, per_gene), design) in enumerate(
            zip(groups, designs), start=1
        ):
            product = per_gene(design[:, left] * design[:, right])
            np.divide(product, counts, out=table[:, kernel, moment], where=has_pairs)
        if is_self:
            covariance = covariance / 2 - product
        np.divide(covariance, 2 * pairs, out=table[:, kernel, 0], where=has_pairs)
        if kernel in layout.cross_indices:
            table[:, kernel] *= 2
    for moment, (rows, counts, per_gene) in enumerate(groups, start=1):
        independent = model._design(layout.independent_indices, None, rows)
        for position, index in enumerate(layout.independent_indices):
            np.divide(
                per_gene(independent[:, position]),
                counts,
                out=table[:, index, moment],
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

    group_col selects self pairs, in genes with two variants or more;
    group_col1/group_col2 select cross pairs, in genes with a variant of each. The
    result has the covariance of the pairs and the variance in each group, from
    the same genes: a gene that the fit excluded for a kernel group with a part in
    the readout is left out. include_genes optionally restricts reporting to a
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
    heritable = np.flatnonzero(np.isin(fit.kernel_labels, fit.heritable_labels))
    projection, groups = projection[:, heritable], kernel_groups[heritable]
    # A gene counts if the fit had it for every kernel with a part in the readout.
    part = projection.any(axis=(0, 2))
    keep = (pair_counts > 0) & gene_group_mask[:, groups[part]].all(axis=1)
    if include_genes is not None:
        include_genes = set(include_genes)
        if unknown := include_genes - set(genes):
            raise ValueError(f"unknown projection genes: {sorted(unknown)}")
        keep &= np.asarray([gene in include_genes for gene in genes])
    if not keep.any():
        raise ValueError("no eligible genes for the requested covariance readout")
    annot = model.gene_annot_matrix()
    # Each block's kept genes, summed against every gene annotation, so the
    # point is the total and a replicate is the total less its block.
    n_blocks = fit.n_jk_blocks
    sums = np.empty((n_blocks, annot.shape[1], projection[0].size))
    for block in range(n_blocks):
        rows = np.flatnonzero(keep & (block_of == block))
        sums[block] = annot[rows].T @ projection[rows].reshape(len(rows), sums.shape[2])
    sums = sums.reshape(n_blocks, annot.shape[1], *projection.shape[1:])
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
