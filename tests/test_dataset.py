"""Dataset construction, caller ordering, and per-gene LD alignment."""

from __future__ import annotations

import logging
from zipfile import ZipFile

import numpy as np
import polars as pl
import pytest
import scipy.sparse as sps
from conftest import write_ldm

import kasm
from kasm.dataset import Dataset, parse_variant_ids
from kasm import _core
from kasm.ldm import (
    LDM,
    LDMLoader,
    _block_eigen,
    _dense_pinv_quadform,
    _pack_chunk,
    _pinv_quadforms,
    _sparse_pinv_quadform,
)

# ---------------------------------------------------------------------------
# Variant IDs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "variant_id",
    [
        "1:1000:A",  # too few fields
        "1:1000:A:G:extra",  # too many fields
        "1:abc:A:G",  # non-numeric position
        "1:1.9:A:G",  # fractional position
        "1:1e3:A:G",  # non-canonical scientific notation
        "1:001:A:G",  # non-canonical leading zeros
        "1:0:A:G",  # positions are one-based
        "1:-4:A:G",  # negative position
        "1:nan:A:G",  # non-finite position
        "1:inf:A:G",  # non-finite position
        "99:1000:A:G",  # unknown chromosome
        "chr1:1000:A:G",  # chromosome prefix is not canonical
        "x:1000:A:G",  # chromosome case is canonical
        "M:1000:A:G",  # mitochondrial chromosome is MT
        "1:1000::G",  # empty reference allele
        "1:1000:A:",  # empty alternate allele
        None,  # null ID
    ],
)
def test_variant_id_entry_points_reject_the_same_malformed_ids(variant_id):
    with pytest.raises(ValueError):
        parse_variant_ids(["1:1000:A:G", variant_id])
    with pytest.raises(ValueError, match="not canonical"):
        _dataset_from_rows([("1:1000:A:G", "G"), (variant_id, "G")])


# ---------------------------------------------------------------------------
# Caller ordering
# ---------------------------------------------------------------------------


def test_public_variant_sorting_is_canonical_stable_and_collision_safe():
    frame = pl.DataFrame(
        {
            "variant": ["X:2:A:G", "2:10:A:T", "2:3:C:A", "MT:1:G:A", "2:3:C:A"],
            "gene": ["GX", "G2", "G2", "GMT", "G3"],
            "row": [0, 1, 2, 3, 4],
            "__kasm_sort_pos": [10, 11, 12, 13, 14],
        }
    )

    ordered = kasm.sort_variant_df(frame)
    assert ordered["row"].to_list() == [2, 4, 1, 0, 3]
    assert ordered["__kasm_sort_pos"].to_list() == [12, 14, 11, 10, 13]
    gene_ordered = kasm.sort_variant_df(frame, gene_col="gene")
    assert gene_ordered["gene"].to_list() == ["G2", "G2", "G3", "GX", "GMT"]
    tied = pl.DataFrame({"variant": ["1:1:A:G", "1:1:A:G"], "gene": ["Z", "A"]})
    assert kasm.sort_variant_df(tied, gene_col="gene")["gene"].to_list() == ["A", "Z"]
    with pytest.raises(ValueError, match="canonical"):
        kasm.sort_variant_df(frame.with_columns(pl.lit("chr2:3:C:A").alias("variant")))


@pytest.mark.parametrize("far", [False, True], ids=["genome", "past_packing"])
def test_variant_sorting_matches_sorting_the_parsed_keys(far):
    """Ties at a position go by allele bytes, then gene with nulls first, then
    row; genes then group in the order of their first variant."""
    rng = np.random.default_rng(5)
    rank = {str(c): c for c in range(1, 23)} | {"X": 23, "Y": 24, "MT": 25}
    chroms, alleles = (
        ["1", "2", "10", "22", "X", "Y", "MT"],
        ["A", "AC", "A1", "*", "é"],
    )
    n = 400
    start = 2**62 if far else 1
    rows = [
        (
            str(rng.choice(chroms)),
            int(start + rng.integers(0, 4)),
            str(rng.choice(alleles)),
            str(rng.choice(alleles)),
            None if rng.random() < 0.1 else f"G{rng.integers(0, 9)}",
        )
        for _ in range(n)
    ]
    frame = pl.DataFrame(
        {
            "variant": [f"{c}:{p}:{r}:{a}" for c, p, r, a, _ in rows],
            "gene": [g for *_, g in rows],
            "row": np.arange(n),
        }
    )

    def key(i):
        c, p, r, a, g = rows[i]
        return (
            rank[c],
            p,
            r.encode(),
            a.encode(),
            g is not None,
            (g or "").encode(),
            i,
        )

    genomic = sorted(range(n), key=key)
    assert kasm.sort_variant_df(frame)["row"].to_list() == sorted(
        range(n), key=lambda i: key(i)[:4] + (i,)
    )
    place = {row: k for k, row in enumerate(genomic)}
    first = {}
    for row in genomic:
        first.setdefault(rows[row][4], place[row])
    grouped = sorted(
        genomic,
        key=lambda i: (-1 if rows[i][4] is None else first[rows[i][4]], place[i]),
    )
    assert kasm.sort_variant_df(frame, gene_col="gene")["row"].to_list() == grouped


def test_variant_sorting_moves_runs_of_rows_together():
    # Two genes each sorted within, out of genomic order: their rows move as
    # two runs, into one chunk per column.
    positions = range(1, 129)
    frame = pl.DataFrame(
        {
            "variant": [f"1:{p + 1000}:A:G" for p in positions]
            + [f"1:{p}:C:T" for p in positions],
            "gene": ["B"] * 128 + ["A"] * 128,
            "row": np.arange(256),
            "value": np.linspace(0.0, 1.0, 256),
        }
    )
    ordered = kasm.sort_variant_df(frame, gene_col="gene")
    assert ordered["row"].to_list() == [*range(128, 256), *range(128)]
    assert ordered.schema == frame.schema
    assert ordered["value"].n_chunks() == 1


def _dataset_from_rows(rows, **kwargs):
    variant_df = pl.DataFrame(
        {
            "variant": [row[0] for row in rows],
            "gene": [row[1] for row in rows],
            "beta": np.zeros(len(rows)),
            "se": np.ones(len(rows)),
        },
        schema={
            "variant": pl.String,
            "gene": pl.String,
            "beta": pl.Float64,
            "se": pl.Float64,
        },
    )
    return Dataset(
        variant_df, beta_col="beta", se_col="se", sample_size=100.0, **kwargs
    )


def test_dataset_retains_caller_gene_and_variant_order():
    dataset = _dataset_from_rows(
        [
            ("11:10:A:G", "LATE"),
            ("2:70:A:G", "MIDDLE"),
            ("2:50:A:G", "MIDDLE"),
            ("X:5:A:G", "LAST"),
            ("1:99:A:G", "FIRST"),
        ]
    )
    assert dataset.genes == ["LATE", "MIDDLE", "LAST", "FIRST"]
    assert dataset.variants_per_gene == {
        "LATE": 1,
        "MIDDLE": 2,
        "LAST": 1,
        "FIRST": 1,
    }
    assert dataset.variant_df("MIDDLE")["variant"].to_list() == [
        "2:70:A:G",
        "2:50:A:G",
    ]

    single_gene = _dataset_from_rows(
        [
            ("1:10:A:T", "G"),
            ("1:10:A:C", "G"),
            ("1:2:G:A", "G"),
            ("1:10:AA:C", "G"),
        ]
    )
    assert single_gene.variant_df()["variant"].to_list() == [
        "1:10:A:T",
        "1:10:A:C",
        "1:2:G:A",
        "1:10:AA:C",
    ]


def test_dataset_rejects_noncontiguous_gene_rows(test_variant_df, test_dataset):
    rng = np.random.default_rng(0)
    shuffled = test_variant_df[rng.permutation(len(test_variant_df))]
    with pytest.raises(ValueError, match="rows for each gene must be contiguous"):
        Dataset(
            shuffled,
            beta_col="BETA",
            se_col="SE",
            sample_size=test_dataset.sample_size,
        )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_rejects_variants_assigned_to_multiple_genes():
    with pytest.raises(ValueError, match="duplicate variant IDs"):
        _dataset_from_rows([("1:1:A:G", "G1"), ("1:1:A:G", "G2")])


def test_rejects_empty_variant_df():
    with pytest.raises(ValueError, match="empty"):
        _dataset_from_rows([])


@pytest.mark.parametrize(
    "column,values,message",
    [
        ("se", [0.0], "positive and finite"),
        ("se", [np.nan], "positive and finite"),
        ("beta", [np.inf], "finite"),
    ],
)
def test_rejects_unusable_summary_statistics(column, values, message):
    variant_df = pl.DataFrame(
        {"variant": ["1:1:A:G"], "gene": ["G"], "beta": [0.0], "se": [1.0]}
    )
    variant_df = variant_df.with_columns(pl.Series(column, values))
    with pytest.raises(ValueError, match=message):
        Dataset(variant_df, beta_col="beta", se_col="se", sample_size=100.0)


def test_rejects_missing_summary_statistic_column():
    with pytest.raises(KeyError, match="absent_col"):
        Dataset(
            pl.DataFrame(
                {"variant": ["1:1:A:G"], "gene": ["G"], "beta": [0.0], "se": [1.0]}
            ),
            beta_col="beta",
            se_col="absent_col",
            sample_size=100.0,
        )


@pytest.mark.parametrize("sample_size", [0.0, -1.0, np.nan])
def test_rejects_unusable_sample_size(sample_size):
    with pytest.raises(ValueError, match="sample_size"):
        Dataset(
            pl.DataFrame(
                {"variant": ["1:1:A:G"], "gene": ["G"], "beta": [0.0], "se": [1.0]}
            ),
            beta_col="beta",
            se_col="se",
            sample_size=sample_size,
        )


def test_gene_df_may_cover_extra_genes_and_is_aligned_by_name():
    gene_df = pl.DataFrame(
        {"gene": ["LAST", "FIRST", "MIDDLE", "UNUSED"], "annot": [3.0, 1.0, 2.0, 99.0]}
    )
    dataset = _dataset_from_rows(
        [("1:1:A:G", "FIRST"), ("2:1:A:G", "MIDDLE"), ("3:1:A:G", "LAST")],
        gene_df=gene_df,
    )
    assert dataset.gene_df()["gene"].to_list() == ["FIRST", "MIDDLE", "LAST"]
    np.testing.assert_array_equal(dataset.gene_values("annot"), [1.0, 2.0, 3.0])


def test_gene_df_defines_inner_gene_overlap_without_reordering_variants(caplog):
    gene_df = pl.DataFrame(
        {"gene": ["MIDDLE", "LATE", "UNUSED"], "annot": [2.0, 1.0, 99.0]}
    )
    with caplog.at_level(logging.INFO, logger="kasm"):
        dataset = _dataset_from_rows(
            [
                ("3:1:A:G", "LATE"),
                ("2:1:A:G", "MISSING"),
                ("1:10:A:G", "MIDDLE"),
                ("1:2:A:G", "MIDDLE"),
            ],
            gene_df=gene_df,
        )

    assert dataset.variant_df().select("variant", "gene").rows() == [
        ("3:1:A:G", "LATE"),
        ("1:10:A:G", "MIDDLE"),
        ("1:2:A:G", "MIDDLE"),
    ]
    assert dataset.genes == ["LATE", "MIDDLE"]
    assert dataset.variants_per_gene == {"LATE": 1, "MIDDLE": 2}
    assert dataset.gene_df()["gene"].to_list() == ["LATE", "MIDDLE"]
    np.testing.assert_array_equal(dataset.gene_values("annot"), [1.0, 2.0])
    assert "event=gene_df_alignment" in caplog.text
    assert "input_genes=3 retained_genes=2 dropped_genes=1" in caplog.text
    assert "input_variants=4 retained_variants=3 dropped_variants=1" in caplog.text
    assert "extra_gene_df_genes=1" in caplog.text


def test_rejects_gene_df_without_overlapping_genes():
    gene_df = pl.DataFrame({"gene": ["OTHER"], "annot": [1.0]})
    with pytest.raises(ValueError, match="no overlapping genes"):
        _dataset_from_rows([("1:1:A:G", "FIRST")], gene_df=gene_df)


def test_rejects_non_numeric_gene_df_column():
    gene_df = pl.DataFrame({"gene": ["FIRST"], "label": ["x"]})
    with pytest.raises(ValueError, match="numeric"):
        _dataset_from_rows([("1:1:A:G", "FIRST")], gene_df=gene_df)


# ---------------------------------------------------------------------------
# Column access
# ---------------------------------------------------------------------------


def test_returned_values_are_read_only_whatever_the_input_dtype(
    synthetic_dataset, test_dataset
):
    """Input numeric dtypes normalize once; reducers always see float64."""
    assert synthetic_dataset.variant_df()["score32"].dtype == pl.Float64
    assert synthetic_dataset.variant_df()["carriers"].dtype == pl.Float64
    dtypes = {test_dataset.variant_df()[col].dtype for col in ("BETA", "AF", "N")}
    assert dtypes == {pl.Float64}

    for values in (
        synthetic_dataset.variant_values("beta"),
        synthetic_dataset.variant_values("score32"),
        synthetic_dataset.variant_values("carriers"),
        synthetic_dataset.variant_values(["score32", "carriers"]),
        synthetic_dataset.variant_values("score", synthetic_dataset.genes[0]),
        synthetic_dataset.gene_values("constraint_low"),
        synthetic_dataset.gene_values(["constraint_low", "constraint_high"]),
        synthetic_dataset.beta,
        synthetic_dataset.se,
        test_dataset.variant_values("BETA"),
        test_dataset.variant_values("N"),
        test_dataset.beta,
    ):
        assert not values.flags.writeable
        assert values.dtype == np.float64
        with pytest.raises(ValueError, match="read-only"):
            values[0] = 1.0


def test_column_arrays_are_zero_copy_views_of_polars_buffers(synthetic_dataset):
    """Dataset tables own the only numeric buffers."""
    for values in (
        synthetic_dataset.beta,
        synthetic_dataset.variant_values("score"),
        synthetic_dataset.gene_values("constraint_low"),
    ):
        assert values.base is not None
        assert values.flags.owndata is False
    assert np.shares_memory(
        synthetic_dataset.variant_values("score"),
        synthetic_dataset.variant_df()["score"].to_numpy(allow_copy=False),
    )
    assert np.shares_memory(
        synthetic_dataset.gene_values("constraint_low"),
        synthetic_dataset.gene_df()["constraint_low"].to_numpy(allow_copy=False),
    )


def test_dataset_owns_normalized_input_buffers():
    beta = np.array([0.1, 0.2])
    score = np.array([1, 2], dtype=np.int32)
    dataset = Dataset(
        pl.DataFrame(
            {
                "variant": ["1:1:A:G", "1:2:C:T"],
                "gene": ["G", "G"],
                "beta": beta,
                "se": [0.01, 0.02],
                "score": score,
            }
        ),
        beta_col="beta",
        se_col="se",
        sample_size=100.0,
    )
    beta[:] = 9.0
    score[:] = 9
    np.testing.assert_array_equal(dataset.beta, [0.1, 0.2])
    np.testing.assert_array_equal(dataset.variant_values("score"), [1.0, 2.0])


@pytest.mark.parametrize("n_chunks", [1, 3])
def test_dataset_without_some_genes_owns_normalized_buffers(n_chunks):
    """Rows of genes that are not in the gene table go in the same copy."""
    beta = np.array([0.1, 0.2, 0.3])
    variant_df = pl.DataFrame(
        {
            "variant": ["1:1:A:G", "1:2:C:T", "1:3:C:T"],
            "gene": ["G", "H", "I"],
            "beta": beta,
            "se": [0.01, 0.02, 0.03],
            "score": np.array([1, 2, 3], dtype=np.int32),
            "flag": [True, False, False],
        }
    )
    if n_chunks > 1:
        variant_df = pl.concat(variant_df.iter_slices(1), rechunk=False)
    assert variant_df["beta"].n_chunks() == n_chunks
    dataset = Dataset(
        variant_df,
        gene_df=pl.DataFrame({"gene": ["I", "G"], "x": [1, 2]}),
        beta_col="beta",
        se_col="se",
        sample_size=100.0,
    )
    beta[:] = 9.0
    assert dataset.genes == ["G", "I"]
    assert dataset.variant_df()["variant"].to_list() == ["1:1:A:G", "1:3:C:T"]
    np.testing.assert_array_equal(dataset.beta, [0.1, 0.3])
    np.testing.assert_array_equal(dataset.variant_values("score"), [1.0, 3.0])
    np.testing.assert_array_equal(dataset.variant_values("flag"), [1.0, 0.0])
    np.testing.assert_array_equal(dataset.gene_values("x"), [2.0, 1.0])


def test_polars_frames_are_independent_snapshots(synthetic_dataset):
    expected_variant = synthetic_dataset.variant_values("score").copy()
    expected_gene = synthetic_dataset.gene_values("constraint_low").copy()
    variants = synthetic_dataset.variant_df()
    genes = synthetic_dataset.gene_df()
    variants[0, "score"] = 99.0
    genes[0, "constraint_low"] = 99.0

    np.testing.assert_array_equal(
        synthetic_dataset.variant_values("score"), expected_variant
    )
    np.testing.assert_array_equal(
        synthetic_dataset.gene_values("constraint_low"), expected_gene
    )
    assert synthetic_dataset.variant_df()[0, "score"] != 99.0
    assert synthetic_dataset.gene_df()[0, "constraint_low"] != 99.0
    with pytest.raises(AttributeError):
        synthetic_dataset.sample_size = 1
    with pytest.raises(AttributeError):
        synthetic_dataset.ldm_source = None


def test_added_variant_columns_give_the_dataset_a_new_table_would(test_dataset):
    rng = np.random.default_rng(0)
    beta = rng.normal(scale=0.01, size=test_dataset.n_variants)
    flag = rng.random(test_dataset.n_variants) < 0.3
    blocks = test_dataset._panel_blocks()
    derived = test_dataset.with_variant_columns({"BETA": beta, "flag": flag})
    fresh = Dataset(
        test_dataset.variant_df().with_columns(BETA=beta, flag=flag),
        gene_df=test_dataset.gene_df(),
        beta_col="BETA",
        se_col="SE",
        sample_size=test_dataset.sample_size,
        ldm=test_dataset.ldm_source,
    )
    assert derived.variant_df().equals(fresh.variant_df())
    assert derived.gene_df().equals(fresh.gene_df())
    assert derived.genes == fresh.genes
    assert derived._panel_blocks() is blocks
    np.testing.assert_array_equal(derived.beta, beta)
    assert not derived.variant_values("flag").flags.writeable
    assert np.shares_memory(
        derived.variant_values("flag"),
        derived.variant_df()["flag"].to_numpy(allow_copy=False),
    )
    assert "flag" not in test_dataset.variant_df().columns
    assert not np.array_equal(test_dataset.beta, beta)
    options = kasm.KernelOptions(maf_col="AF", burden_cols=["constant", "flag"])
    derived_stats = kasm.Model(derived, options).compute_suffstats().suffstats
    fresh_stats = kasm.Model(fresh, options).compute_suffstats().suffstats
    np.testing.assert_array_equal(derived_stats.quadform, fresh_stats.quadform)
    np.testing.assert_array_equal(derived_stats.pair_trace(), fresh_stats.pair_trace())


def test_copies_share_the_ld_that_any_of_them_loads(test_dataset):
    dataset = test_dataset.with_ldm(test_dataset.ldm_source)
    copy = dataset.with_variant_columns({"BETA": 2 * dataset.beta})
    assert dataset._panel_blocks() is copy._panel_blocks()
    assert dataset._panel_blocks() is not dataset.with_ldm(None)._panel_blocks()


def test_another_ld_panel_shares_the_tables(test_dataset):
    options = kasm.KernelOptions(maf_col="AF", burden_cols=["constant"])
    panel = test_dataset.ldm_source
    blocks = test_dataset._panel_blocks()
    without = test_dataset.with_ldm(None)
    assert without.ldm_source is None
    assert test_dataset._panel_blocks() is blocks
    assert np.shares_memory(without.beta, test_dataset.beta)
    for derived, ldm in ((without, None), (without.with_ldm(panel), panel)):
        fresh = Dataset(
            test_dataset.variant_df(),
            gene_df=test_dataset.gene_df(),
            beta_col="BETA",
            se_col="SE",
            sample_size=test_dataset.sample_size,
            ldm=ldm,
        )
        derived_stats, fresh_stats = (
            kasm.Model(dataset, options).compute_suffstats().suffstats
            for dataset in (derived, fresh)
        )
        np.testing.assert_array_equal(derived_stats.quadform, fresh_stats.quadform)
        np.testing.assert_array_equal(
            derived_stats.pair_trace(), fresh_stats.pair_trace()
        )


@pytest.mark.parametrize(
    ("name", "values", "message"),
    [
        ("variant", np.zeros(3), "cannot set variant column"),
        ("label", np.zeros(3), "is not numeric"),
        ("score", np.zeros(2), "has shape"),
        ("score", np.array(["a", "b", "c"]), "must be numeric"),
        ("score", np.array([0.0, np.nan, 1.0]), "must be finite"),
        ("se", np.array([0.1, 0.0, 0.1]), "must be positive"),
    ],
)
def test_added_variant_columns_are_checked(name, values, message):
    dataset = Dataset(
        pl.DataFrame(
            {
                "variant": ["1:1:A:G", "1:2:C:T", "1:3:A:C"],
                "gene": ["G", "G", "H"],
                "beta": [0.1, 0.2, 0.3],
                "se": [0.1, 0.1, 0.1],
                "label": ["a", "b", "c"],
            }
        ),
        beta_col="beta",
        se_col="se",
        sample_size=100.0,
    )
    with pytest.raises(ValueError, match=message):
        dataset.with_variant_columns({name: values})


def test_boolean_annotations_are_numeric_dataset_columns(synthetic):
    variants = synthetic.variant_df.with_columns((pl.col("score") > 0.5).alias("flag"))
    genes = synthetic.gene_df.with_columns(
        (pl.col("constraint_low") > 0).alias("gene_flag")
    )
    dataset = Dataset(
        variants,
        gene_df=genes,
        beta_col="beta",
        se_col="se",
        sample_size=50_000,
    )

    np.testing.assert_array_equal(
        dataset.variant_values("flag"),
        (dataset.variant_values("score") > 0.5).astype(float),
    )
    np.testing.assert_array_equal(
        dataset.gene_values("gene_flag"),
        dataset.gene_values("constraint_low"),
    )


# ---------------------------------------------------------------------------
# LD: the stored-panel convention
# ---------------------------------------------------------------------------


def test_panel_ld_equals_correlation_of_the_genotypes_it_came_from(
    synthetic, synthetic_dataset
):
    """The current-format panel reproduces its source genotype correlations."""
    for gene in ("GENE_A", "GENE_C"):
        variant_ids = synthetic_dataset.variant_df(gene)["variant"].to_list()
        got = synthetic_dataset.load_ldm(gene).toarray()
        np.testing.assert_allclose(
            got, synthetic.genotype_correlation(variant_ids), rtol=0, atol=1e-12
        )


def test_uncovered_variants_get_an_identity_row(synthetic_dataset):
    """A panel-monomorphic variant carries no LD, so it must not be dropped."""
    variant_ids = synthetic_dataset.variant_df("GENE_D")["variant"].to_list()
    ldm = synthetic_dataset.load_ldm("GENE_D")
    dense = ldm.toarray()

    np.testing.assert_allclose(dense, np.eye(len(variant_ids)), atol=1e-12)
    assert ldm.n_covered == len(variant_ids) - 1


def test_off_panel_variant_between_correlated_variants(synthetic, synthetic_dataset):
    """The scatter-index test: LD must land either side of an absent variant.

    GENE_E's middle variant is in no panel while its neighbours are strongly
    correlated, so writing the covered block at the wrong offsets shows up.
    """
    variant_ids = synthetic_dataset.variant_df("GENE_E")["variant"].to_list()
    assert variant_ids == ["3:1000:A:G", "3:1500:C:T", "3:2000:G:C"]

    ldm = synthetic_dataset.load_ldm("GENE_E")
    dense = ldm.toarray()
    assert ldm.n_covered == 2

    # The absent variant is uncorrelated with everything; its neighbours are not.
    np.testing.assert_allclose(dense[1], [0.0, 1.0, 0.0], atol=1e-12)
    flanking = synthetic.genotype_correlation(["3:1000:A:G", "3:2000:G:C"])
    assert abs(flanking[0, 1]) > 0.1
    np.testing.assert_allclose(dense[0, 2], flanking[0, 1], atol=1e-12)
    np.testing.assert_allclose(dense[0, 0], 1.0, atol=1e-12)
    np.testing.assert_allclose(dense[2, 2], 1.0, atol=1e-12)


def test_extra_panel_variants_are_excluded(synthetic, synthetic_dataset, tmp_path):
    """GENE_C's panel holds a variant that variant_df does not.

    Its presence must not perturb the LD among the requested variants, which is
    checked by rewriting the panel without it.
    """
    assert "2:6500:C:A" in synthetic.panel_variants["GENE_C"]
    query = synthetic_dataset.variant_df("GENE_C")["variant"].to_list()
    with_extra = synthetic_dataset.load_ldm("GENE_C").toarray()
    assert with_extra.shape == (len(query),) * 2

    columns = [synthetic.variant_order.index(vid) for vid in query]
    path = write_ldm(
        tmp_path / "panel.ldm",
        {"GENE_C": (query, synthetic.genotypes[:, columns])},
    )
    without_extra = LDMLoader(path).load_gene_ldm("GENE_C", query).toarray()
    np.testing.assert_allclose(with_extra, without_extra, atol=1e-12)


def test_panel_row_order_does_not_matter(synthetic, tmp_path):
    """GENE_C's panel is shuffled; a sorted rewrite must give the same LD."""
    panel = synthetic.panel_variants["GENE_C"]
    assert panel != sorted(panel), "fixture should ship a shuffled panel"

    sorted_panel = sorted(panel)
    columns = [synthetic.variant_order.index(vid) for vid in sorted_panel]
    path = write_ldm(
        tmp_path / "panel.ldm",
        {"GENE_C": (sorted_panel, synthetic.genotypes[:, columns])},
    )

    query = [
        vid for vid in synthetic.variant_order if vid in set(panel) - {"2:6500:C:A"}
    ]
    shuffled = LDMLoader(synthetic.ldm_path).load_gene_ldm("GENE_C", query)
    resorted = LDMLoader(path).load_gene_ldm("GENE_C", query)
    np.testing.assert_allclose(shuffled.toarray(), resorted.toarray(), atol=1e-12)


def test_query_order_permutes_the_result(synthetic):
    """Subsetting and reordering follow the requested variant order."""
    query = ["1:1000:A:G", "1:2000:C:T", "1:3000:G:A"]
    loader = LDMLoader(synthetic.ldm_path)
    forward = loader.load_gene_ldm("GENE_A", query).toarray()
    reverse = loader.load_gene_ldm("GENE_A", query[::-1]).toarray()
    np.testing.assert_allclose(forward, reverse[::-1, ::-1], atol=1e-12)

    single = loader.load_gene_ldm("GENE_A", ["1:2000:C:T"]).toarray()
    np.testing.assert_allclose(single, [[1.0]], atol=1e-12)


def test_missing_gene_is_an_error(synthetic, synthetic_dataset):
    with pytest.raises(KeyError, match="not in the LD panel"):
        LDMLoader(synthetic.ldm_path).load_gene_ldm("NOT_A_GENE", ["1:1000:A:G"])
    with pytest.raises(KeyError, match="not in this dataset"):
        synthetic_dataset.load_ldm("NOT_A_GENE")


@pytest.mark.parametrize("through_blocks", [False, True])
def test_dataset_gene_absent_from_panel_uses_identity_and_logs_at_debug(
    synthetic_ldm_path, caplog, through_blocks
):
    dataset = _dataset_from_rows(
        [("1:1000:A:G", "NOT_IN_PANEL"), ("1:2000:C:T", "NOT_IN_PANEL")],
        ldm=synthetic_ldm_path,
    )

    with caplog.at_level(logging.DEBUG, logger="kasm"):
        if through_blocks:
            dataset._panel_blocks()
        np.testing.assert_array_equal(
            dataset.load_ldm("NOT_IN_PANEL").toarray(), np.eye(2)
        )
    (record,) = [
        r for r in caplog.records if "event=ldm_gene_missing" in r.getMessage()
    ]
    assert record.levelno == logging.DEBUG
    assert "gene=NOT_IN_PANEL" in record.getMessage()


def test_duplicate_requested_ids_are_an_error(synthetic):
    with pytest.raises(ValueError, match="duplicate variant IDs requested"):
        LDMLoader(synthetic.ldm_path).load_gene_ldm(
            "GENE_A", ["1:1000:A:G", "1:1000:A:G"]
        )


def test_empty_panel_falls_back_to_identity(synthetic, tmp_path):
    path = write_ldm(tmp_path / "panel.ldm", {"GENE": ([], np.empty((2, 0)))})
    ldm = LDMLoader(path).load_gene_ldm("GENE", ["1:1000:A:G", "1:2000:C:T"])
    np.testing.assert_array_equal(ldm.toarray(), np.eye(2))
    assert ldm.n_covered == 0


def test_datasets_on_one_panel_share_its_blocks(synthetic_ldm_path):
    first, second = (
        _dataset_from_rows([(variant, "GENE_A")], ldm=synthetic_ldm_path)
        for variant in ("1:1000:A:G", "1:2000:C:T")
    )
    blocks = first._panel_blocks(), second._panel_blocks()
    assert blocks[0].data is blocks[1].data
    assert not blocks[0].data.flags.writeable
    np.testing.assert_array_equal(blocks[0].located, [0])
    np.testing.assert_array_equal(blocks[1].located, [1])


def test_a_dataset_on_few_genes_unpacks_only_their_blocks(
    synthetic, synthetic_dataset, monkeypatch
):
    """Its own blocks give the same LD as the whole panel the others share."""
    from kasm import ldm as ldm_module

    shared = synthetic_dataset._panel_blocks()
    monkeypatch.setattr(ldm_module, "_OWN_BLOCKS_SHARE", 1.0)
    gene = synthetic_dataset.genes[1]
    rows = synthetic.variant_df.filter(pl.col("gene") == gene)
    part = Dataset(
        rows,
        beta_col="beta",
        se_col="se",
        sample_size=100.0,
        ldm=synthetic_dataset.ldm_source,
    )
    own = part._panel_blocks()
    assert own.data is not shared.data
    np.testing.assert_array_equal(own.block, [0])
    assert len(own.row_offset) == 2
    np.testing.assert_array_equal(
        part.load_ldm(gene).toarray(), synthetic_dataset.load_ldm(gene).toarray()
    )


def test_a_few_genes_scaled_ld_unpacks_only_their_blocks(test_dataset):
    """It is the same as from the whole panel, for any genes in any order."""
    whole, few = (test_dataset.with_ldm(test_dataset.ldm_source) for _ in range(2))
    copy = few.with_variant_columns({"BETA": 2 * few.beta})
    whole._panel_blocks()
    scale = np.random.default_rng(3).uniform(0.5, 2.0, size=few.n_variants)
    for genes in (few.genes[7:4:-2], few.genes[:1], []):
        for dataset in (few, copy):
            pairs = zip(
                dataset._scaled_ldms(genes, scale),
                whole._scaled_ldms(genes, scale),
                strict=True,
            )
            for got, expected in pairs:
                np.testing.assert_array_equal(got.toarray(), expected.toarray())
        assert not few._blocks
        assert list(few._few_blocks) == list(copy._few_blocks) == [tuple(genes)]


def test_the_cached_panel_is_let_go_before_another_is_unpacked(
    synthetic_ldm_path, tmp_path, monkeypatch
):
    from kasm import ldm as ldm_module

    copy = tmp_path / "copy.ldm"
    copy.write_bytes(synthetic_ldm_path.read_bytes())
    seen = []
    unpack = ldm_module._unpack_blocks

    def record(path, version, positions):
        seen.append(len(ldm_module._WHOLE_PANEL))
        return unpack(path, version, positions)

    monkeypatch.setattr(ldm_module, "_unpack_blocks", record)
    monkeypatch.setattr(ldm_module, "_OWN_BLOCKS_SHARE", 0.0)
    for path in (synthetic_ldm_path, copy):
        _dataset_from_rows([("1:1000:A:G", "GENE_A")], ldm=path)._panel_blocks()
    assert seen[-1] == 0
    assert len(ldm_module._WHOLE_PANEL) == 1


@pytest.mark.parametrize("own_blocks", [False, True])
def test_a_bad_panel_block_fails_only_datasets_that_use_it(
    tmp_path, monkeypatch, own_blocks
):
    from kasm import ldm as ldm_module

    if own_blocks:
        monkeypatch.setattr(ldm_module, "_OWN_BLOCKS_SHARE", 1.0)
    path = tmp_path / "panel.ldm"
    with ZipFile(path, "w") as archive:
        archive.writestr("matrix/BAD.bin", _pack_chunk(sps.csr_matrix([[np.nan]]), [0]))
        archive.writestr("matrix/GOOD.bin", _pack_chunk(sps.eye(1), [0.0]))
        archive.writestr("meta/genes.txt", b"BAD\nGOOD")
        archive.writestr(
            "meta/gene_byte_offsets.i8", np.array([0, 10, 20], "<i8").tobytes()
        )
        archive.writestr("meta/variant_ids.txt", b"1:1000:A:G1:2000:C:T")

    good = _dataset_from_rows([("1:2000:C:T", "GOOD")], ldm=path)
    np.testing.assert_array_equal(good._panel_blocks().located, [0])
    bad = _dataset_from_rows([("1:1000:A:G", "BAD")], ldm=path)
    with pytest.raises(ValueError, match="non-finite values for 'BAD'"):
        bad._panel_blocks()


def _raw_chunk(indptr, indices):
    """A stored block exactly as given, bypassing the writer's sorting."""
    from kasm.ldm import _CHUNK, _CHUNK_MAGIC

    n, nnz = len(indptr) - 1, len(indices)
    return b"".join(
        (
            _CHUNK.pack(_CHUNK_MAGIC, n, nnz),
            np.asarray(indptr, "<i4").tobytes(),
            np.asarray(indices, "<i4").tobytes(),
            np.full(nnz, 0.5, "<f8").tobytes(),
            np.zeros(n, "<f8").tobytes(),
        )
    )


def _two_variant_panel(path, payload, ids=b"1:1000:A:G\n1:2000:C:T"):
    with ZipFile(path, "w") as archive:
        archive.writestr("matrix/G.bin", payload)
        archive.writestr("meta/genes.txt", b"G")
        archive.writestr(
            "meta/gene_byte_offsets.i8", np.array([0, len(ids)], "<i8").tobytes()
        )
        archive.writestr("meta/variant_ids.txt", ids)
    return path


@pytest.mark.parametrize(
    ("indptr", "indices", "message"),
    [
        ([0, 2, 4], [0, 2, 0, 1], "invalid CSR column index"),
        ([0, 2, 4], [1, 0, 0, 1], "sorted, distinct, mirrored"),
        ([0, 2, 4], [0, 0, 0, 1], "sorted, distinct, mirrored"),
        ([0, 2, 3], [0, 1, 1], "sorted, distinct, mirrored"),
        ([0, 1, 3], [0, 0, 1], "sorted, distinct, mirrored"),
    ],
    ids=["out_of_range", "unsorted", "repeated", "unmirrored", "unmirrored_lower"],
)
def test_malformed_panel_blocks_are_rejected(tmp_path, indptr, indices, message):
    """The sweep reads a block as symmetric CSR with sorted, distinct indices."""
    path = _two_variant_panel(tmp_path / "panel.ldm", _raw_chunk(indptr, indices))
    dataset = _dataset_from_rows([("1:1000:A:G", "G"), ("1:2000:C:T", "G")], ldm=path)
    with pytest.raises(ValueError, match=message):
        dataset._panel_blocks()


def test_crlf_panel_ids_align_like_lf_ones(tmp_path):
    payload = _pack_chunk(sps.csr_matrix([[1.0, 0.5], [0.5, 1.0]]), [0.0, 0.0])
    rows = [("1:1000:A:G", "G"), ("1:2000:C:T", "G")]
    for name, ids in (
        ("lf", b"1:1000:A:G\n1:2000:C:T"),
        ("crlf", b"1:1000:A:G\r\n1:2000:C:T\r\n"),
    ):
        path = _two_variant_panel(tmp_path / f"{name}.ldm", payload, ids)
        dataset = _dataset_from_rows(rows, ldm=path)
        np.testing.assert_array_equal(dataset._panel_blocks().located, [0, 1])
        np.testing.assert_allclose(
            dataset.load_ldm("G").toarray(), [[1.0, 0.5], [0.5, 1.0]]
        )


def test_closing_a_dataset_releases_the_panel(synthetic, synthetic_ldm_path):
    with Dataset(
        synthetic.variant_df,
        gene_df=synthetic.gene_df,
        beta_col="beta",
        se_col="se",
        sample_size=100.0,
        ldm=str(synthetic_ldm_path),
    ) as dataset:
        dataset.load_ldm("GENE_A")
        loader = dataset._ldm_loader
        assert not loader._file.closed
    # The archive handle itself is released, not merely forgotten.
    assert loader._file.closed
    assert dataset._ldm_loader is None
    # Still usable afterwards; the loader is simply reopened.
    assert dataset.load_ldm("GENE_A").shape == (3, 3)


def test_no_ldm_source_gives_exact_identity(synthetic_dataset_no_ld):
    for gene in synthetic_dataset_no_ld.genes:
        m = synthetic_dataset_no_ld.variants_per_gene[gene]
        np.testing.assert_array_equal(
            synthetic_dataset_no_ld.load_ldm(gene).toarray(), np.eye(m)
        )


def test_dense_panel_ld_equals_the_loaded_ld(
    synthetic_dataset, synthetic_dataset_no_ld, test_dataset
):
    """The compiled dense read covers off-panel, extra-panel and absent LD."""
    for dataset in (synthetic_dataset, synthetic_dataset_no_ld, test_dataset):
        blocks = dataset._panel_blocks()
        for number, gene in enumerate(dataset.genes):
            np.testing.assert_array_equal(
                blocks.dense(number, dataset.gene_slice(gene)),
                dataset.load_ldm(gene).toarray(),
            )


def test_ldm_scale_matches_dense_diagonal_multiplication():
    ldm = LDM(
        sps.csr_matrix([[2.0, 0.5, 0.0], [0.5, 3.0, 1.0], [0.0, 1.0, 4.0]]),
        np.array([0.1, 0.2, 0.3]),
    )
    d = np.array([2.0, 3.0, 5.0])
    np.testing.assert_allclose(
        ldm.scale(d).toarray(), np.diag(d) @ ldm.toarray() @ np.diag(d)
    )


def test_ldm_product_is_scipys_sparse_product_less_the_rank_one_part():
    rng = np.random.default_rng(5)
    dense = np.where(rng.random((40, 40)) < 0.2, rng.normal(size=(40, 40)), 0.0)
    sparse = sps.csr_matrix(dense + dense.T)
    mean = rng.normal(size=40)
    ldm = LDM(sparse, mean)
    operands = (
        rng.normal(size=40),
        rng.normal(size=(40, 3)),
        rng.normal(size=(3, 40)).T,  # strided
        np.ones((40, 0)),
    )
    for other in operands:
        expected = sparse @ other - np.multiply.outer(mean, mean @ other)
        np.testing.assert_allclose(ldm @ other, expected, rtol=1e-14, atol=1e-14)
    with pytest.raises(ValueError, match="dimension mismatch"):
        ldm @ np.ones(39)


def test_scaled_ldms_match_each_genes_scaled_ldm(monkeypatch):
    """Aligned in one pass, a permuted, partly off-panel gene's scaled LD is
    entry for entry the scaled LD read gene by gene."""
    from kasm import ldm as ldm_module
    from kasm.ldm import PanelBlocks

    rng = np.random.default_rng(11)
    factor = rng.normal(size=(6, 6))
    block = sps.csr_matrix(np.where(rng.random((6, 6)) < 0.5, factor + factor.T, 0.0))
    block = (block + block.T + sps.eye(6)).tocsr()
    block.sort_indices()
    blocks = PanelBlocks(
        # Gene 0 reads panel rows in a scrambled order, one variant off the
        # panel; gene 1 has no block.
        located=np.array([4, 0, -1, 5, 2, 1, -1, -1], dtype=np.int32),
        block=np.array([0, -1], dtype=np.int32),
        row_offset=np.array([0, 6]),
        indptr_offset=np.array([0, 7]),
        nnz_offset=np.array([0, block.nnz]),
        indptr=block.indptr.astype(np.int32),
        indices=block.indices.astype(np.int32),
        data=block.data,
        mean=rng.normal(size=6),
    )
    scale = rng.uniform(0.5, 2.0, size=8)
    rows = [slice(0, 6), slice(6, 8)]
    monkeypatch.setattr(ldm_module, "_ALIGN_ENTRIES", 3)  # one gene per pass
    for gene, (got, part) in enumerate(
        zip(blocks.scaled_ldms([0, 1], rows, scale), rows)
    ):
        expected = blocks.ldm(gene, part).scale(scale[part])
        for name in ("indptr", "indices", "data"):
            np.testing.assert_array_equal(
                getattr(got._sparse, name), getattr(expected._sparse, name)
            )
        np.testing.assert_array_equal(got._mean, expected._mean)
        assert got.n_covered == expected.n_covered
        other = rng.normal(size=(part.stop - part.start, 2))
        np.testing.assert_array_equal(got @ other, expected @ other)


# ---------------------------------------------------------------------------
# Pseudo-inverse quadratic forms
# ---------------------------------------------------------------------------


def _dense_reference(model, rtol=1e-6):
    dataset = model.dataset
    beta_tilde = dataset.beta / (dataset.se**2 * dataset.sample_size)
    values, ranks = [], []
    for gene in dataset.genes:
        rows = dataset.gene_slice(gene)
        covariance = dataset.load_ldm(gene).scale(model.variant_scale(gene)).toarray()
        value, rank = _dense_pinv_quadform(covariance, beta_tilde[rows], rtol)
        values.append(value)
        ranks.append(rank)
    return np.array(values), np.array(ranks)


@pytest.mark.parametrize("maf_scaled", [False, True])
def test_ld_pinv_quadform_matches_dense_eigendecomposition(
    synthetic_dataset, synthetic_dataset_no_ld, oracle_dataset, maf_scaled
):
    for dataset in (synthetic_dataset, synthetic_dataset_no_ld, oracle_dataset):
        maf_col = "af" if "af" in dataset.variant_df().columns else "AF"
        model = kasm.Model(
            dataset,
            kasm.KernelOptions(
                maf_col=maf_col if maf_scaled else None,
                burden_cols=["constant"],
                variant_variance_from_maf=maf_scaled,
            ),
        )
        result = model.compute_ld_pinv_quadform()
        values, ranks = _dense_reference(model)
        assert result["gene"].to_list() == dataset.genes
        np.testing.assert_array_equal(result["rank"].to_numpy(), ranks)
        np.testing.assert_allclose(result["quadform"].to_numpy(), values, rtol=1e-10)


def test_pinv_quadforms_handle_null_directions_and_eigenvalues_near_the_cut():
    # Gene 0: two identical variants (a null direction orthogonal to m), solved
    # by Sherman-Morrison. Gene 1: m nearly unit, so R = I - m m' has an
    # eigenvalue of 1e-9 coupled to m and needs the secular equation. Gene 2:
    # a singleton.
    sparse = sps.block_diag(
        [sps.csr_matrix(np.full((2, 2), 1.0)), np.eye(2), np.array([[2.0]])],
        format="csr",
    )
    mean = np.r_[0.2, 0.2, np.sqrt((1 - 1e-9) / 2) * np.ones(2), 0.5]
    vector = np.array([0.3, -0.1, 0.7, 0.2, 1.1])
    gene_offset = np.array([0, 2, 4, 5])
    values, ranks, n_secular, n_dense = _pinv_quadforms(
        sparse, mean, vector, gene_offset, 1e-6
    )
    assert (n_secular, n_dense) == (1, 0)
    dense = sparse.toarray() - np.outer(mean, mean)
    for gene in range(3):
        rows = slice(gene_offset[gene], gene_offset[gene + 1])
        value, rank = _dense_pinv_quadform(dense[rows, rows], vector[rows], 1e-6)
        assert ranks[gene] == rank
        assert values[gene] == pytest.approx(value, rel=1e-10)
    assert list(ranks) == [1, 1, 1]


def _secular_pinv_quadforms(blocks, means, vectors, rtol=1e-6):
    """Every gene's answer from the secular equation alone."""
    sparse = sps.block_diag(blocks, format="csr")
    gene_offset = np.cumsum([0, *(len(mean) for mean in means)]).astype(np.int64)
    d, (z, c) = _block_eigen(
        sps.csr_matrix((sparse + sparse.T) / 2),
        (np.concatenate(means), np.concatenate(vectors)),
    )
    genes = np.arange(len(means), dtype=np.int64)
    return _core.rank_one_pinv_quadforms(d, z, c, gene_offset, genes, rtol)


def test_secular_pinv_quadforms_match_dense_eigendecomposition_on_every_gene(
    synthetic_dataset, synthetic_dataset_no_ld, oracle_dataset
):
    for dataset in (synthetic_dataset, synthetic_dataset_no_ld, oracle_dataset):
        model = kasm.Model(dataset, kasm.KernelOptions(burden_cols=["constant"]))
        beta_tilde = dataset.beta / (dataset.se**2 * dataset.sample_size)
        ldms = [
            dataset.load_ldm(gene).scale(model.variant_scale(gene))
            for gene in dataset.genes
        ]
        values, ranks, status = _secular_pinv_quadforms(
            [ldm._sparse for ldm in ldms],
            [ldm._mean for ldm in ldms],
            [beta_tilde[dataset.gene_slice(gene)] for gene in dataset.genes],
        )
        dense_values, dense_ranks = _dense_reference(model)
        assert not status.any()
        np.testing.assert_array_equal(ranks, dense_ranks)
        np.testing.assert_allclose(values, dense_values, rtol=1e-10)


@pytest.mark.parametrize("size", [1, 2, 3, 40, 300])
@pytest.mark.parametrize("stored_as_float32", [False, True])
def test_secular_pinv_quadforms_match_dense_eigendecomposition_on_singular_ld(
    size, stored_as_float32
):
    # Repeated genotype columns make S singular along m; float32 storage leaves
    # z at rounding noise on those null directions, and identical singletons
    # give clusters of equal eigenvalues.
    rng = np.random.default_rng(size)
    genotypes = rng.binomial(2, rng.uniform(0.001, 0.3, size), (400, size)) * 1.0
    repeated = rng.choice(size, size // 4, replace=False)
    genotypes[:, repeated] = genotypes[:, [0]]
    singletons = np.zeros((400, size))
    singletons[rng.choice(400, size), np.arange(size)] = 1.0
    singletons[:, ::3] = singletons[:, [0]]
    blocks, means, vectors = [], [], []
    for x in (genotypes, singletons):
        second = x.T @ x / len(x)
        if stored_as_float32:
            second = second.astype(np.float32).astype(float)
        blocks.append(sps.csr_matrix(second))
        means.append(x.mean(axis=0))
        vectors.append(rng.normal(size=size))
    values, ranks, status = _secular_pinv_quadforms(blocks, means, vectors)
    assert not status.any()
    for gene, (block, mean, vector) in enumerate(zip(blocks, means, vectors)):
        covariance = block.toarray() - np.outer(mean, mean)
        value, rank = _dense_pinv_quadform(covariance, vector, 1e-6)
        assert ranks[gene] == rank
        assert values[gene] == pytest.approx(value, rel=1e-9)


@pytest.mark.parametrize("stored_as_float32", [False, True])
@pytest.mark.parametrize("repeats", [0, 1, 25])
def test_sparse_pinv_quadform_matches_dense_eigendecomposition(
    repeats, stored_as_float32
):
    # One connected block, with a null direction for each repeated genotype.
    rng = np.random.default_rng(repeats)
    genotypes = rng.binomial(2, rng.uniform(0.001, 0.02, 320), (600, 320)) * 1.0
    genotypes = genotypes[:, genotypes.any(axis=0)]
    genotypes[:, 1 : repeats + 1] = genotypes[:, [0]]
    second = genotypes.T @ genotypes / len(genotypes)
    if stored_as_float32:
        second = second.astype(np.float32).astype(float)
    mean = genotypes.mean(axis=0)
    vector = rng.normal(size=len(mean))
    value, rank = _dense_pinv_quadform(second - np.outer(mean, mean), vector, 1e-6)
    observed = _sparse_pinv_quadform(sps.csr_matrix(second), mean, vector, 1e-6)
    assert observed[1] == rank <= len(mean) - repeats
    assert observed[0] == pytest.approx(value, rel=1e-9)


def test_large_blocks_are_solved_from_the_sparse_factorization(
    synthetic_dataset, oracle_dataset, monkeypatch
):
    from kasm import ldm

    calls = []

    def recording(*args):
        calls.append(_sparse_pinv_quadform(*args))
        return calls[-1]

    monkeypatch.setattr(ldm, "_LARGE_BLOCK", 2)
    monkeypatch.setattr(ldm, "_sparse_pinv_quadform", recording)
    for dataset in (synthetic_dataset, oracle_dataset):
        model = kasm.Model(dataset, kasm.KernelOptions(burden_cols=["constant"]))
        result = model.compute_ld_pinv_quadform()
        values, ranks = _dense_reference(model)
        np.testing.assert_array_equal(result["rank"].to_numpy(), ranks)
        np.testing.assert_allclose(result["quadform"].to_numpy(), values, rtol=1e-10)
    assert calls and None not in calls


def test_sparse_pinv_quadform_rejects_negative_supported_eigenvalues():
    sparse = sps.csr_matrix(np.diag([1.0, 2.0, 3.0, -0.1]))
    with pytest.raises(np.linalg.LinAlgError, match="negative supported"):
        _sparse_pinv_quadform(sparse, np.zeros(4), np.ones(4), 1e-6)


def test_pinv_quadforms_solve_densely_when_the_secular_roots_fail(monkeypatch):
    def failing(d, z, c, gene_offset, genes, rtol):
        return (
            np.zeros(len(genes)),
            np.zeros(len(genes), dtype=np.int64),
            np.full(len(genes), 2, dtype=np.int8),
        )

    monkeypatch.setattr(_core, "rank_one_pinv_quadforms", failing)
    sparse = sps.csr_matrix(np.eye(2))
    mean = np.sqrt((1 - 1e-9) / 2) * np.ones(2)
    vector = np.array([0.7, 0.2])
    values, ranks, n_secular, n_dense = _pinv_quadforms(
        sparse, mean, vector, np.array([0, 2]), 1e-6
    )
    value, rank = _dense_pinv_quadform(np.eye(2) - np.outer(mean, mean), vector, 1e-6)
    assert (n_secular, n_dense) == (1, 1)
    assert (values[0], ranks[0]) == (value, rank)


def test_dense_pinv_quadform_uses_the_qr_eigensolver(monkeypatch):
    from kasm import ldm

    drivers = []
    original = ldm.eigh

    def recording(matrix, **kwargs):
        drivers.append(kwargs.get("driver"))
        return original(matrix, **kwargs)

    monkeypatch.setattr(ldm, "eigh", recording)
    assert _dense_pinv_quadform(np.eye(2), np.ones(2), 1e-6) == (2.0, 2)
    assert drivers == ["ev"]


def test_pinv_quadforms_reject_negative_supported_eigenvalues():
    sparse = sps.csr_matrix(np.array([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(np.linalg.LinAlgError, match="negative supported"):
        _pinv_quadforms(sparse, np.zeros(2), np.ones(2), np.array([0, 2]), 1e-6)


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------


def test_real_panel_ld_is_valid_for_every_gene(test_dataset):
    for gene in test_dataset.genes:
        ldm = test_dataset.load_ldm(gene)
        dense = ldm.toarray()
        assert dense.shape == (test_dataset.variants_per_gene[gene],) * 2
        np.testing.assert_allclose(dense, dense.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(dense), 1.0, atol=1e-10)
        # Cholesky of A + 1e-8 I succeeds exactly when min eigenvalue > -1e-8.
        np.linalg.cholesky(dense + 1e-8 * np.eye(len(dense)))
