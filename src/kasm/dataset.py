"""One trait's gene-grouped variant table with aligned per-gene LD."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from kasm._logging import logger

if TYPE_CHECKING:
    from kasm.ldm import LDM, LDMLoader

INDEX_NAMES = ("variant", "gene")
_CHROM_RANK = {str(i): i for i in range(1, 23)} | {
    "X": 23,
    "Y": 24,
    "MT": 25,
}


def _variant_series(variant_ids) -> pl.Series:
    if isinstance(variant_ids, pl.Series):
        ids = variant_ids.rename("variant")
    else:
        try:
            ids = pl.Series("variant", variant_ids)
        except (TypeError, ValueError) as error:
            raise ValueError("variant IDs must be strings") from error
    if ids.is_empty():
        return ids.cast(pl.String)
    if ids.dtype != pl.String:
        raise ValueError("variant IDs must be strings")
    return ids


def _check_variant_ids(ids: pl.Series) -> None:
    """Reject nulls and IDs that are not canonical [chr]:[pos]:[ref]:[alt]."""
    from kasm import _core

    bad = np.empty(len(ids), dtype=np.uint8)
    if _core.check_variant_ids(ids, bad):
        examples = ids.filter(pl.Series(bad.astype(bool))).head(5).to_list()
        raise ValueError(
            f"{int(np.count_nonzero(bad))} variant IDs are not canonical "
            f"[chr]:[pos]:[ref]:[alt]: {examples}"
        )


def _split_variant_ids(ids: pl.Series) -> pl.DataFrame:
    """Checked IDs' chromosome rank, position, reference and alternate, and
    the chromosome as spelled."""
    _check_variant_ids(ids)
    fields = ids.str.split_exact(":", 3).struct.unnest()
    return fields.select(
        pl.col("field_0")
        .replace_strict(_CHROM_RANK, default=None, return_dtype=pl.Int64)
        .alias("chrom_rank"),
        pl.col("field_1").cast(pl.Int64, strict=False).alias("pos"),
        pl.col("field_2").alias("ref"),
        pl.col("field_3").alias("alt"),
        pl.col("field_0").alias("chrom"),
    )


def parse_variant_ids(variant_ids) -> pl.DataFrame:
    """Validate and split IDs, including their canonical string spelling."""
    parsed = _split_variant_ids(_variant_series(variant_ids))
    return parsed.select(
        "chrom_rank",
        "pos",
        "ref",
        "alt",
        pl.concat_str(["chrom", "pos", "ref", "alt"], separator=":").alias("variant"),
    )


def _dense_codes(values: pl.Series) -> np.ndarray:
    """Int32 codes 0, 1, ... in the values' sort order, and -1 for nulls."""
    if values.dtype == pl.String:
        names = values.drop_nulls().unique().sort()
        values = values.cast(pl.Enum(names)).to_physical()
    else:
        values = values.rank("dense") - 1
    return values.cast(pl.Int32).fill_null(-1).to_numpy()


def sort_variant_df(
    frame: pl.DataFrame, *by: str, gene_col: str | None = None
) -> pl.DataFrame:
    """Sort variants canonically, optionally grouping genes by genomic position.

    The order comes from the IDs, gene names and leading keys alone; the
    frame's rows then move once into that order.
    """
    from kasm import _core

    if not isinstance(frame, pl.DataFrame) or "variant" not in frame.columns:
        raise ValueError("frame must be a Polars DataFrame with a variant column")
    if gene_col is not None:
        if by:
            raise ValueError("gene_col cannot be combined with leading sort keys")
        if gene_col not in frame.columns:
            raise ValueError(f"frame must contain {gene_col!r}")
    ids = _variant_series(frame["variant"])
    _check_variant_ids(ids)
    # Genomic order, ties by gene name; with a gene column, each gene's
    # variants together, genes in the order of their first variant there,
    # genes left null first.
    gene = None if gene_col is None or ids.is_empty() else _dense_codes(frame[gene_col])
    order = np.empty(len(ids), dtype=np.int64)
    _core.variant_order(ids, gene, order)
    if by:
        # Then stably by the leading keys.
        order = order[
            frame.select(by)[order]
            .select(pl.int_range(pl.len()).sort_by(*by, maintain_order=True))
            .to_series()
            .to_numpy()
        ]
    if np.array_equal(order, np.arange(len(order))):
        return frame.clone()
    # Rows that keep their neighbors, such as a gene's variants in a frame
    # sorted within genes, move as slices, which copies faster than a gather.
    starts = np.flatnonzero(np.diff(order, prepend=-2) != 1)
    if len(starts) * 64 > len(order):
        return frame.select(pl.all().gather(order))
    lengths = np.diff(np.append(starts, len(order)))
    return pl.concat(
        [
            frame.slice(int(start), int(length))
            for start, length in zip(order[starts], lengths, strict=True)
        ],
        rechunk=True,
    )


class Dataset:
    """One trait's variant-level summary statistics, annotations, and LD.

    Parameters
    ----------
    variant_df : polars.DataFrame
        Contains explicit ``variant`` and ``gene`` columns. Variant IDs are
        unique and canonical ``[chr]:[pos]:[ref]:[alt]``. Rows are retained in
        their supplied order and each gene must occupy exactly one contiguous
        block. Gene order is the order of first appearance.
    gene_df : polars.DataFrame or None
        Gene-level covariates keyed by ``gene`` and aligned by name rather than
        by row order. Genes absent from this table are removed from
        ``variant_df`` without reordering the retained rows, and extra rows are
        ignored. ``None`` means no gene-level covariates.
    beta_col, se_col : str
        Marginal effect estimate and its standard error.
    sample_size : float
        GWAS sample size N.
    ldm : str, Path, or None
        Per-gene LD panel. ``None`` means LD-free (identity correlation),
        which exists so that estimators can be checked against hand
        computations.
    """

    def __init__(
        self,
        variant_df: pl.DataFrame,
        *,
        gene_df: pl.DataFrame | None = None,
        beta_col: str,
        se_col: str,
        sample_size: float,
        ldm: str | Path | None = None,
    ):
        _check_variant_df(variant_df)
        for col in (beta_col, se_col):
            if col not in variant_df.columns:
                raise KeyError(f"variant_df has no column {col!r}")
        if not np.isfinite(sample_size) or sample_size <= 0:
            raise ValueError(f"sample_size must be positive, got {sample_size!r}")

        keep, aligned_gene_df = _align_gene_df(variant_df, gene_df)
        variant_df = _owned_variant_df(variant_df, keep)

        self.beta_col = beta_col
        self.se_col = se_col
        self._sample_size = float(sample_size)
        self._ldm_source = None if ldm is None else str(ldm)
        self._ldm_loader: LDMLoader | None = None
        # The aligned panel blocks once loaded. Datasets of the same variants and
        # panel share this list, so whichever needs them first loads them for all.
        self._blocks: list = []
        # The blocks of the few genes that were asked for last, by these genes.
        self._few_blocks: dict = {}
        # Read-only arrays derived from the variant columns, shared by every
        # Model on this Dataset.
        self._derived: dict = {}

        for col in (beta_col, se_col):
            if variant_df.schema[col] != pl.Float64:
                raise ValueError(f"{col!r} must be numeric")
        variant_columns = _float_columns(variant_df)
        se = variant_columns[se_col]
        # Owned Float64 buffers hold nulls as NaN, so finiteness covers both.
        invalid_numeric = [
            column
            for column, values in variant_columns.items()
            if not np.isfinite(values).all()
        ]
        if se_col in invalid_numeric or (se <= 0).any():
            raise ValueError(f"{se_col!r} must be positive and finite")
        if beta_col in invalid_numeric:
            raise ValueError(f"{beta_col!r} must be finite")
        if invalid_numeric:
            raise ValueError(
                "variant_df numeric columns must contain only finite values; "
                f"invalid: {invalid_numeric}"
            )

        self.n_variants = len(variant_df)
        runs = variant_df["gene"].rle().struct.unnest()
        ends = np.cumsum(runs["len"].to_numpy(), dtype=np.int64)
        starts = ends - runs["len"].to_numpy()
        genes = tuple(runs["value"].to_list())
        if len(set(genes)) != len(genes):
            raise ValueError("variant_df rows for each gene must be contiguous")
        gene_slices = {
            gene: slice(int(start), int(end))
            for gene, start, end in zip(genes, starts, ends)
        }

        self._variant_df = variant_df
        self._gene_df = aligned_gene_df
        self._variant_columns = variant_columns
        self._gene_columns = _float_columns(aligned_gene_df)
        self._genes = genes
        self._gene_slices = MappingProxyType(gene_slices)
        self._gene_number = MappingProxyType(
            {gene: number for number, gene in enumerate(genes)}
        )
        self._variants_per_gene = MappingProxyType(
            {gene: rows.stop - rows.start for gene, rows in gene_slices.items()}
        )

    # -- column access -------------------------------------------------------

    def variant_df(self, gene: str | None = None) -> pl.DataFrame:
        """Independent Polars snapshot, optionally restricted to one gene."""
        if gene is None:
            return self._variant_df.clone()
        rows = self._gene_slices[gene]
        return self._variant_df.slice(rows.start, rows.stop - rows.start)

    def gene_df(self) -> pl.DataFrame:
        """Independent Polars gene table in Dataset order."""
        return self._gene_df.clone()

    def variant_values(self, columns, gene: str | None = None):
        """Float64 variant column values, for one gene or for all variants.

        A single column name gives a 1-d array; a list gives a 2-d array with
        one column per name, in the order requested. Results are read-only
        views on the dataset's buffers, so a reducer that needs to write must
        copy. This keeps the contract independent of the input dtypes.
        """
        rows = slice(None) if gene is None else self._gene_slices[gene]
        return _numeric_values(self._variant_columns, columns, rows, "variant_df")

    def gene_values(self, columns):
        """Float64 gene covariate values in dataset gene order. Read-only."""
        return _numeric_values(self._gene_columns, columns, slice(None), "gene_df")

    def with_variant_columns(self, columns: Mapping[str, object]) -> Dataset:
        """This dataset with numeric variant columns added or replaced.

        ``columns`` maps each name to one finite number or Boolean per
        variant, in dataset order; a replaced ``se_col`` must stay positive.
        The result keeps this dataset's variants, genes, gene table, sample
        size and LD, and shares its aligned LD, so it skips the checks and LD
        alignment of a new ``Dataset``. Simulation replicates
        and added indicator columns are built this way.
        """
        if not isinstance(columns, Mapping) or not columns:
            raise ValueError("columns must be a non-empty mapping of names to values")
        added = []
        for name, values in columns.items():
            if not isinstance(name, str) or name in INDEX_NAMES:
                raise ValueError(f"cannot set variant column {name!r}")
            if name in self._variant_df.columns and name not in self._variant_columns:
                raise ValueError(f"variant column {name!r} is not numeric")
            values = np.asarray(values)
            if values.shape != (self.n_variants,):
                raise ValueError(
                    f"variant column {name!r} has shape {values.shape}, "
                    f"expected {(self.n_variants,)}"
                )
            if values.dtype.kind not in "biuf":
                raise ValueError(f"variant column {name!r} must be numeric")
            values = np.array(values, dtype=np.float64, copy=True)
            if not np.isfinite(values).all():
                raise ValueError(f"variant column {name!r} must be finite")
            if name == self.se_col and (values <= 0).any():
                raise ValueError(f"{self.se_col!r} must be positive and finite")
            added.append(pl.Series(name, values))
        derived = object.__new__(Dataset)
        derived.__dict__.update(self.__dict__)
        derived._variant_df = self._variant_df.with_columns(added)
        derived._variant_columns = _float_columns(derived._variant_df)
        derived._ldm_loader = None
        derived._derived = {}
        return derived

    def with_ldm(self, ldm: str | Path | None) -> Dataset:
        """This dataset with another LD panel, or without LD for ``None``.

        The result shares this dataset's tables, so it skips the checks and
        the memory of a new ``Dataset``. Models with and without LD on the
        same variants are built this way.
        """
        derived = object.__new__(Dataset)
        derived.__dict__.update(self.__dict__)
        derived._ldm_source = None if ldm is None else str(ldm)
        derived._ldm_loader = None
        derived._blocks = []
        derived._few_blocks = {}
        return derived

    @property
    def beta(self) -> np.ndarray:
        return self.variant_values(self.beta_col)

    @property
    def se(self) -> np.ndarray:
        return self.variant_values(self.se_col)

    @property
    def sample_size(self) -> float:
        return self._sample_size

    @property
    def ldm_source(self) -> str | None:
        return self._ldm_source

    def gene_slice(self, gene: str) -> slice:
        """Row slice of *gene* in the supplied gene-major ordering."""
        return self._gene_slices[gene]

    def _gene_variant_ids(self, gene: str) -> pl.Series:
        rows = self._gene_slices[gene]
        return self._variant_df["variant"].slice(rows.start, rows.stop - rows.start)

    @property
    def genes(self) -> list[str]:
        return list(self._genes)

    @property
    def n_genes(self) -> int:
        return len(self._genes)

    @property
    def variants_per_gene(self) -> Mapping[str, int]:
        return self._variants_per_gene

    # -- LD ------------------------------------------------------------------

    def _get_ldm_loader(self) -> LDMLoader:
        if self._ldm_loader is None:
            from kasm.ldm import LDMLoader

            self._ldm_loader = LDMLoader(self.ldm_source)
        return self._ldm_loader

    def load_ldm(self, gene: str) -> LDM:
        """Correlation-scale LD for *gene*, aligned to its variant order."""
        from kasm.ldm import LDM

        if gene not in self._gene_slices:
            raise KeyError(f"gene {gene!r} is not in this dataset")
        if self.ldm_source is None:
            return LDM.identity(self.variants_per_gene[gene])
        # Once the panel is in memory, read the gene's block from it rather
        # than from the file. A loop over every gene primes it with
        # _panel_blocks(); one gene alone need not unpack the whole panel.
        if self._blocks:
            return self._blocks[0].ldm(self._gene_number[gene], self._gene_slices[gene])
        loader = self._get_ldm_loader()
        if gene not in loader:
            logger.debug(
                "event=ldm_gene_missing gene=%s source=%s fallback=identity",
                gene,
                self.ldm_source,
            )
            return LDM.identity(self.variants_per_gene[gene])
        return loader.load_gene_ldm(gene, self._gene_variant_ids(gene), _canonical=True)

    def _scaled_ldms(self, genes, scale: np.ndarray):
        """Yield each gene's LD scaled by ``scale``, a diagonal over every variant.

        Gene by gene, exactly ``load_ldm(gene).scale(scale[gene_slice(gene)])``,
        read from the panel blocks in compiled passes. A few genes alone need
        not unpack the whole panel.
        """
        from kasm.ldm import _OWN_BLOCKS_SHARE

        genes = tuple(genes)
        slices = [self._gene_slices[gene] for gene in genes]
        if self._blocks or len(genes) >= _OWN_BLOCKS_SHARE * self.n_genes:
            numbers = [self._gene_number[gene] for gene in genes]
            return self._panel_blocks().scaled_ldms(numbers, slices, scale)
        if genes not in self._few_blocks:
            self._few_blocks.clear()
            self._few_blocks[genes] = self._load_panel_blocks(genes)
        ends = np.cumsum([0, *(rows.stop - rows.start for rows in slices)])
        return self._few_blocks[genes].scaled_ldms(
            range(len(genes)),
            [slice(*bounds) for bounds in zip(ends[:-1], ends[1:], strict=True)],
            np.concatenate([scale[rows] for rows in slices] or [scale[:0]]),
        )

    def _panel_blocks(self):
        """Every gene's aligned panel block, loaded once for all shared copies."""
        if not self._blocks:
            self._blocks.append(self._load_panel_blocks(self._genes))
        return self._blocks[0]

    def _load_panel_blocks(self, genes):
        """The aligned blocks of some genes, whose rows follow one another."""
        from kasm.ldm import PanelBlocks

        slices = [self._gene_slices[gene] for gene in genes]
        sizes = [rows.stop - rows.start for rows in slices]
        gene_offset = np.cumsum([0, *sizes], dtype=np.int64)
        if self.ldm_source is None:
            return PanelBlocks.identity(len(genes), int(gene_offset[-1]))
        loader = self._get_ldm_loader()
        for gene in genes:
            if gene not in loader:
                logger.debug(
                    "event=ldm_gene_missing gene=%s source=%s fallback=identity",
                    gene,
                    self.ldm_source,
                )
        ids = self._variant_df["variant"]
        if len(genes) < self.n_genes:
            parts = [ids.slice(rows.start, size) for rows, size in zip(slices, sizes)]
            ids = pl.concat(parts or [ids.slice(0, 0)], rechunk=True)
        return loader._load_blocks(genes, ids, gene_offset)

    def close(self) -> None:
        """Release the LD panel handle."""
        if self._ldm_loader is not None:
            self._ldm_loader.close()
            self._ldm_loader = None

    def __enter__(self) -> "Dataset":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"Dataset(n_variants={self.n_variants}, n_genes={self.n_genes}, "
            f"sample_size={self.sample_size:g}, ldm={self.ldm_source!r})"
        )


def _float_columns(frame: pl.DataFrame) -> dict[str, np.ndarray]:
    """Read-only NumPy views of every Float64 column."""
    columns = {}
    for name, dtype in frame.schema.items():
        if dtype == pl.Float64:
            values = frame[name].to_numpy(writable=False, allow_copy=False)
            values.flags.writeable = False
            columns[name] = values
    return columns


def _numeric_values(columns_by_name, columns, rows, table_name):
    """Expose validated Float64 buffers; only multi-column access allocates."""
    names = [columns] if isinstance(columns, str) else columns
    for column in names:
        if column not in columns_by_name:
            raise KeyError(
                f"{table_name} has no numeric column {column!r}; "
                f"available: {sorted(columns_by_name)}"
            )
    if isinstance(columns, str):
        return columns_by_name[columns][rows]
    values = np.column_stack([columns_by_name[column][rows] for column in names])
    values.flags.writeable = False
    return values


def _numeric_dtype(dtype: pl.DataType) -> bool:
    return dtype.is_numeric() or dtype == pl.Boolean


def _invalid_numeric(values: pl.Series) -> bool:
    return bool(values.null_count() or not values.is_finite().all())


def _float_series(values: pl.Series) -> pl.Series:
    """Own one contiguous Float64 buffer independent of the caller's input."""
    return pl.Series(
        values.name,
        np.array(values, dtype=np.float64, copy=True, order="C"),
    )


def _check_variant_df(frame: pl.DataFrame) -> None:
    """Validate a variant table's labels."""
    if not isinstance(frame, pl.DataFrame):
        raise TypeError("variant_df must be a Polars DataFrame")
    missing = set(INDEX_NAMES) - set(frame.columns)
    if missing:
        raise ValueError(
            "Polars variant_df must contain columns "
            f"{INDEX_NAMES}, missing {sorted(missing)}"
        )
    if frame.height == 0:
        raise ValueError("variant_df is empty")
    if frame["variant"].dtype != pl.String or frame["gene"].dtype != pl.String:
        raise ValueError("variant and gene labels must be strings")

    # Accepted IDs are canonical and unchanged. Distinct sorted hashes rule
    # out repeats; only equal hashes need the exact comparison.
    ids = frame["variant"]
    _check_variant_ids(ids)
    hashes = np.sort(ids.hash().to_numpy())
    if np.any(hashes[1:] == hashes[:-1]) and ids.is_duplicated().any():
        raise ValueError("variant_df has duplicate variant IDs")


def _owned_variant_df(frame: pl.DataFrame, keep: pl.Series | None) -> pl.DataFrame:
    """The rows ``keep`` of a variant table, all for None, with every numeric
    column in one Float64 buffer independent of the caller's input."""
    columns = []
    for values in frame:
        numeric = _numeric_dtype(values.dtype)
        if keep is not None:
            # Filtering copies the column, but could pass on one whole chunk.
            values = values.rechunk().filter(keep)
            if values.dtype == pl.Float64 and not values.null_count():
                numeric = False
        columns.append(_float_series(values) if numeric else values)
    return pl.DataFrame(columns).rechunk()


def _align_gene_df(
    variant_df: pl.DataFrame, gene_df: pl.DataFrame | None
) -> tuple[pl.Series | None, pl.DataFrame]:
    """Which variants' genes are in the gene table, None for all of them, and
    the table's numeric covariates aligned to these genes."""
    genes = variant_df["gene"].unique(maintain_order=True).to_list()
    if gene_df is None:
        logger.info(
            "event=gene_df_alignment gene_df_provided=false "
            "input_genes=%d retained_genes=%d dropped_genes=0 "
            "input_variants=%d retained_variants=%d dropped_variants=0 "
            "extra_gene_df_genes=0",
            len(genes),
            len(genes),
            variant_df.height,
            variant_df.height,
        )
        return None, pl.DataFrame({"gene": genes}).rechunk()
    if isinstance(gene_df, pl.DataFrame):
        frame = gene_df
        if "gene" not in frame.columns:
            raise ValueError("Polars gene_df must contain a 'gene' column")
        if frame["gene"].dtype != pl.String or frame["gene"].null_count():
            raise ValueError("gene_df gene labels must be strings")
        if frame["gene"].n_unique() != frame.height:
            raise ValueError("gene_df has duplicate gene names")
    else:
        raise TypeError("gene_df must be a Polars DataFrame")
    non_numeric = [
        column
        for column, dtype in frame.schema.items()
        if column != "gene" and not _numeric_dtype(dtype)
    ]
    if non_numeric:
        raise ValueError(f"gene_df columns must be numeric; got {non_numeric}")
    order = pl.DataFrame({"gene": genes}).with_row_index("_gene_rank")
    aligned = order.join(frame, on="gene", how="inner", validate="1:1").sort(
        "_gene_rank"
    )
    if aligned.is_empty():
        raise ValueError("variant_df and gene_df have no overlapping genes")
    keep = None
    if aligned.height < len(genes):
        keep = variant_df["gene"].is_in(aligned["gene"].implode())
    retained = variant_df.height if keep is None else int(keep.sum())
    aligned = aligned.drop("_gene_rank")
    aligned = aligned.with_columns(
        [
            _float_series(aligned[column])
            for column in aligned.columns
            if column != "gene"
        ]
    )
    non_finite = [
        column
        for column in aligned.columns
        if column != "gene" and _invalid_numeric(aligned[column])
    ]
    if non_finite:
        raise ValueError(
            "gene_df numeric columns must contain only finite values; "
            f"invalid: {non_finite}"
        )
    logger.info(
        "event=gene_df_alignment gene_df_provided=true "
        "input_genes=%d retained_genes=%d dropped_genes=%d "
        "input_variants=%d retained_variants=%d dropped_variants=%d "
        "extra_gene_df_genes=%d",
        len(genes),
        aligned.height,
        len(genes) - aligned.height,
        variant_df.height,
        retained,
        variant_df.height - retained,
        frame.height - aligned.height,
    )
    return keep, aligned.rechunk()
