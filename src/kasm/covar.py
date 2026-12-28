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


def _listed_runs(matrix, support):
    """A gene's matrix of pairs as runs of consecutive columns: each row's number
    of runs, and every run's first column and the column after its last."""
    n = len(support)
    if not sps.issparse(matrix):
        matrix = np.asarray(matrix)
    if matrix.shape != (n, n):
        raise ValueError(f"has shape {matrix.shape}, expected {(n, n)}")
    if sps.issparse(matrix):
        matrix = sps.csr_matrix(matrix, copy=True)
        matrix.sum_duplicates()
        listed = matrix.data != 0
        if (matrix.data[listed] != 1).any():
            raise ValueError("must be binary")
        row = np.repeat(np.arange(n), np.diff(matrix.indptr))[listed]
        start = matrix.indices[listed].astype(np.int64)
        code = row * n + start
        diagonal = (row == start).any()
        symmetric = np.array_equal(code, np.sort(start * n + row))
        # A run starts where the entry before it is not its neighbour.
        first = np.ones(len(code), dtype=bool)
        first[1:] = (np.diff(code) != 1) | (np.diff(row) != 0)
        stop = start[np.append(first[1:], True)[: len(code)]] + 1
        row, start = row[first], start[first]
    else:
        pairs = matrix.astype(bool)
        if matrix.dtype != bool and not np.array_equal(matrix, pairs):
            raise ValueError("must be binary")
        diagonal, symmetric = pairs.diagonal().any(), np.array_equal(pairs, pairs.T)
        padded = np.zeros((n, n + 2), dtype=bool)
        padded[:, 1:-1] = pairs
        row, edge = np.divmod(np.flatnonzero(padded[:, 1:] != padded[:, :-1]), n + 1)
        row, start, stop = row[::2], edge[::2], edge[1::2]
    if diagonal:
        raise ValueError("must have zero diagonal")
    if not symmetric:
        raise ValueError("must be symmetric")
    if not support[row].all():
        raise ValueError("has entries outside its kernel group support")
    return np.bincount(row, minlength=n), start.astype(np.int32), stop.astype(np.int32)


_ARRAY_KEYS = {"groups", "position", "low", "high", "exclude"}


def _store_kernel(out, g, rows, kernel):
    """Store the kernel of the ``g``-th gene, whose variants are ``rows``, in the
    arrays that ``_core.covar_moments`` takes. Raises ValueError with what is wrong
    with the kernel."""
    if not isinstance(kernel, Mapping):
        out["listed_only"][g], listed = True, kernel
    elif "groups" not in kernel or not kernel.keys() <= _ARRAY_KEYS:
        raise ValueError(
            "must have groups, and may have position, low, high and exclude; it has "
            f"{sorted(kernel)}"
        )
    else:
        shape = (rows.stop - rows.start,)
        groups = np.asarray(kernel["groups"])
        position = np.asarray(kernel.get("position", out["position"][rows]))
        high = np.asarray(kernel.get("high", np.inf))
        if groups.dtype.kind not in "biu":
            raise ValueError("must have integer or Boolean groups")
        if not groups.shape == position.shape == shape or high.shape not in ((), shape):
            raise ValueError(
                "must have one group and position, and at most one high, per variant"
            )
        # A Boolean group is code 0 for its members, -1 for the others.
        out["group"][rows] = groups.astype(np.int64) - (groups.dtype == bool)
        out["position"][rows] = position
        out["low"][g] = kernel.get("low", 0.0)
        out["high"][rows] = high
        listed = kernel.get("exclude")
    if listed is not None:
        count, start, stop = _listed_runs(listed, out["support"][rows])
        out["listed_ptr"][rows.start + 1 : rows.stop + 1] = count
        out["listed_start"].append(start)
        out["listed_stop"].append(stop)


_NAMES_CHANGED = (
    "extra_covar_kernel_fun must return the same kernel names in the same order for "
    "every gene"
)


def _covar_kernels(model, genes, offset):
    """Every covar kernel of consecutive genes from the caller's functions, by its
    qualified name: its kernel group and its arrays over the genes' variants, of
    which gene ``g`` has ``offset[g]:offset[g + 1]``."""
    dataset, kernels = model.dataset, {}
    n = int(offset[-1])
    first = dataset.gene_slice(genes[0]).start
    for group, function in model.options.extra_covar_kernel_functions():
        column = model.options.kernel_groups[group]["independent_col"]
        support = dataset.variant_values(column)[first : first + n].astype(bool)
        named = {}
        for g, gene in enumerate(genes):
            produced = function(dataset.variant_df(gene))
            if not isinstance(produced, Mapping) or not produced:
                raise ValueError(
                    "extra_covar_kernel_fun must return a non-empty mapping of names "
                    "to kernels"
                )
            if named and list(produced) != list(named):
                raise ValueError(_NAMES_CHANGED)
            for name, kernel in produced.items():
                if name not in named:
                    if not isinstance(name, str) or not name or ":" in name:
                        raise ValueError(
                            "covar kernel names must be non-empty and cannot contain "
                            "':'"
                        )
                    named[name] = dict(
                        support=support,
                        group=np.full(n, -1),
                        position=np.zeros(n),
                        low=np.zeros(len(genes)),
                        high=np.full(n, np.inf),
                        listed_only=np.zeros(len(genes), dtype=bool),
                        listed_ptr=np.zeros(n + 1, dtype=np.int64),
                        listed_start=[np.empty(0, dtype=np.int32)],
                        listed_stop=[np.empty(0, dtype=np.int32)],
                    )
                try:
                    _store_kernel(
                        named[name], g, slice(offset[g], offset[g + 1]), kernel
                    )
                except ValueError as error:
                    raise _kernel_error(f"{group}:{name}", gene, error) from None
        for name, out in named.items():
            for key in ("listed_start", "listed_stop"):
                out[key] = np.concatenate(out[key])
            np.cumsum(out["listed_ptr"], out=out["listed_ptr"])
            kernels[f"{group}:{name}"] = group, out
    return kernels


def _kernel_error(name, gene, problem):
    return ValueError(f"covar kernel {name!r} for {gene!r} {problem}")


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
