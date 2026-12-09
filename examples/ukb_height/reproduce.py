# /// script
# requires-python = ">=3.12"
# dependencies = ["kasm-pkg>=0.1.0", "huggingface_hub>=0.24", "polars>=1.30"]
# ///
"""Reproduce the KASM paper's UK Biobank height estimates from the Hugging Face bundle.

    uv run reproduce.py                      # download the bundle, fit heritability
    uv run reproduce.py --exon               # also fit the exon-grouped models
    uv run reproduce.py --enrichment         # also fit the 20 missense enrichments
    uv run reproduce.py --local-dir BUNDLE   # use a local copy of the bundle

Models follow the paper (manuscript/01-heritability.py, baseline stage, and
02-enrichment.py, subthreshold random enrichment): significant genes are those
with burden_1d p < 0.05 / n_genes; random effects exclude them, fixed effects fit
them, and the mixed estimate sums the two.
"""

from __future__ import annotations

import argparse
import os
import time

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "POLARS_MAX_THREADS",
):
    os.environ.setdefault(_name, "1")

import polars as pl

import kasm

REPO_ID = "khou97/kasm-ukb-height"
MAF_BINS = {"AF_ULTRARARE": (0, 1e-5), "AF_RARE": (1e-5, 1e-4), "AF_LF": (1e-4, 1)}
GENE_COLS = ["q1", "q2", "q3", "q4", "q5"]
SCORES = ["vep.polyphen", "cadd.EsmScoreMissense", "am.pathogenicity"]
MODELS = {
    "mis-scores-maf": ("missense", ["constant", *SCORES]),
    "lof-maf": ("plof", ["constant"]),
    "syn-maf": ("synonymous", ["constant"]),
}
# Paper values: manuscript/DATA/01-heritability/baseline/UKB_EUR.50NA.json, (h2, SE).
EXPECTED_HSQ = {
    "mis-scores-maf": {
        "random": (0.018752450199974, 0.0013736630719313643),
        "fixed": (0.012324931080564474, 0.0003781670535973063),
        "mixed": (0.031077381280538476, 0.0014247668425445548),
    },
    "lof-maf": {
        "random": (0.012441915726011181, 0.001033600527812078),
        "fixed": (0.008154748078670488, 0.00029784078442288007),
        "mixed": (0.02059666380468167, 0.0010756575588722662),
    },
    "syn-maf": {
        "random": (0.001905816678640518, 0.0008287778097003695),
        "fixed": (6.592333285224129e-05, 2.728601325633769e-05),
        "mixed": (0.0019717400114927595, 0.0008292268594125295),
    },
}
# Paper values: manuscript/DATA/01-heritability/exon-*/UKB_EUR.50NA.json, (h2, SE).
EXPECTED_EXON_HSQ = {
    "mis-scores-maf": {
        "random": (0.03003219394841984, 0.0024935483075109563),
        "fixed": (0.02082195616420551, 0.0005739199532263502),
        "mixed": (0.050854150112625354, 0.002558743299864621),
    },
    "lof-maf": {
        "random": (0.013270010808306008, 0.0015699837407920755),
        "fixed": (0.009451694710772177, 0.0003431583823220367),
        "mixed": (0.022721705519078185, 0.0016070490414761324),
    },
    "syn-maf": {
        "random": (0.00043483799645869587, 0.0013505669663529932),
        "fixed": (6.21144983387937e-05, 2.858957041984617e-05),
        "mixed": (0.0004969524947974896, 0.0013508695326125014),
    },
}
# Paper values: manuscript/DATA/02-enrichment/estimates.parquet, (enrichment, SE).
EXPECTED_ENRICHMENT = {
    "primaryseq.volume_large_change": (1.4224492207844799, 0.4462092115170081),
    "primaryseq.hydrophobicity_large_change": (2.228787888292169, 0.2696252893815779),
    "primaryseq.charge_large_change": (2.687491870021852, 0.6717330353393925),
    "netsurfp.disorder_G5": (0.2374525105105967, 0.13017981273479223),
    "netsurfp.q3_c": (0.7534335506111033, 0.053474712813161525),
    "netsurfp.q3_h": (1.428391521570292, 0.1482325933322545),
    "netsurfp.q3_e": (1.6258419535416397, 0.2010292503364774),
    "g2p.transmembrane_uniprot": (2.000577896963107, 0.6118617614048071),
    "netsurfp.buried": (2.4068561081531628, 0.14593032881181944),
    "g2p.intrachain_nonbonded_interaction_pdb": (
        2.0910882067817327,
        0.1573023086494358,
    ),
    "g2p.intrachain_hydrogen_bond_pdb": (2.3223310199878084, 0.2009045694842269),
    "g2p.intrachain_salt_bridge_pdb": (3.805322127227783, 1.03413867376523),
    "g2p.disulfide_bond_uniprot": (9.106364948616218, 7.223023647260373),
    "g2p.interchain_nonbonded_interaction_pdb": (5.993626525756715, 0.9567490909255204),
    "g2p.interchain_hydrogen_bond_pdb": (8.699161742904087, 1.532658193927381),
    "pioneer.PDB": (3.7256517068287223, 0.5527487444637739),
    "pioneer.HM": (6.120017049223595, 2.046861707065333),
    "pioneer.PIONEER_medium": (3.4521774402470955, 0.5766469219527252),
    "pioneer.PIONEER_high": (3.060469764143371, 1.1972489378490125),
    "pioneer.PIONEER_very_high": (11.711432163222666, 5.02832694237088),
}


def load_variants(root, variant_class, columns):
    """Join one class's annotations to the summary statistics, in annotation order."""
    sumstats = pl.read_parquet(f"{root}/sumstats.parquet")
    annots = pl.read_parquet(
        f"{root}/variant_annots.parquet",
        columns=["variant", "gene", "variant_class", *columns],
    ).filter(pl.col("variant_class") == variant_class)
    frame = annots.join(
        sumstats.drop("n"),
        on="variant",
        how="inner",
        validate="1:1",
        maintain_order="left",
    )
    return frame.select("variant", "gene", "beta", "se", "af", *columns), float(
        sumstats["n"][0]
    )


def make_model(root, variant_class, burden_cols, extra_cols=(), by_exon=False):
    if by_exon:
        extra_cols = (*extra_cols, "cds_exon")
    variants, n = load_variants(root, variant_class, [*burden_cols, *extra_cols])
    dataset = kasm.Dataset(
        variants,
        gene_df=pl.read_parquet(f"{root}/gene_annots.parquet"),
        beta_col="beta",
        se_col="se",
        sample_size=n,
        ldm=f"{root}/exome.ldm",
    )
    options = kasm.KernelOptions(
        maf_col="af",
        maf_bins=MAF_BINS,
        gene_annot_cols=GENE_COLS,
        burden_cols=burden_cols,
        burden_by_maf=True,
        overdispersion_cols=["constant"],
        overdispersion_by_maf=True,
        within_gene_group_col="cds_exon" if by_exon else None,
    )
    return kasm.Model(dataset, options)


def fit_heritability(root, name, significant=None, by_exon=False):
    """Random, fixed and mixed h2; significant genes come from burden_1d if not given."""
    variant_class, burden_cols = MODELS[name]
    model = make_model(root, variant_class, burden_cols, by_exon=by_exon)
    model.compute_suffstats()
    if significant is None:
        tests = model.compute_gene_pvalue(method="burden_1d")
        significant = tests.filter(pl.col("pvalue") < 0.05 / len(tests))[
            "gene"
        ].to_list()
    random_fit = kasm.fit_random_effects(model, exclude_genes=significant)
    fixed_fit = kasm.fit_fixed_effects(
        model, include_genes=significant, method="burden"
    )
    mixed = kasm.combine_mixed_effects(random_fit=random_fit, fixed_fit=fixed_fit)
    model.dataset.close()
    estimates = {
        "random": (random_fit.hsq, random_fit.hsq_se),
        "fixed": (fixed_fit.hsq, fixed_fit.hsq_se),
        "mixed": mixed,
    }
    label = f"{name}{' exon' if by_exon else ''}"
    print(f"{label}: {len(significant)} significant genes, {random_fit.n_genes} genes")
    return estimates, significant, random_fit.gene_coef_dict


def fit_enrichment(root, significant, gene_coef):
    """Random-effect enrichment on subthreshold genes, one annotation at a time."""
    annotations = list(EXPECTED_ENRICHMENT)
    model = make_model(root, *MODELS["mis-scores-maf"], extra_cols=annotations)
    model.compute_suffstats(extra_enrich_cols=annotations)
    model.compute_jk_suffstats(exclude_genes=significant)
    init = {column: gene_coef[column] for column in GENE_COLS}
    estimates = {}
    for annotation in annotations:
        _, result = kasm.fit_random_effects(
            model, extra_enrich_col=annotation, init_gene_coef=init
        )
        estimates[annotation] = (result.enrichment(), result.enrichment_se())
    model.dataset.close()
    return estimates


def compare(rows):
    table = pl.DataFrame(
        rows,
        schema=["quantity", "estimate", "se", "paper", "paper_se"],
        orient="row",
    ).with_columns(
        (pl.col("estimate") - pl.col("paper")).alias("diff"),
        (pl.col("se") - pl.col("paper_se")).alias("se_diff"),
    )
    with pl.Config(tbl_rows=-1, tbl_width_chars=200, float_precision=6):
        print(table)
    relative = table.select(
        (pl.col("diff") / pl.col("paper")).abs().max().alias("estimate"),
        (pl.col("se_diff") / pl.col("paper_se")).abs().max().alias("se"),
    ).row(0)
    print(f"max relative difference: estimate {relative[0]:.1e}, SE {relative[1]:.1e}")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--local-dir", help="bundle directory; skips the download")
    parser.add_argument("--exon", action="store_true")
    parser.add_argument("--enrichment", action="store_true")
    args = parser.parse_args()
    root = args.local_dir
    if root is None:
        from huggingface_hub import snapshot_download

        root = snapshot_download(repo_id=args.repo_id, repo_type="dataset")
    started = time.perf_counter()

    rows, significant, gene_coef = [], {}, {}
    for name in MODELS:
        estimates, significant[name], gene_coef[name] = fit_heritability(root, name)
        for kind, (value, se) in estimates.items():
            rows.append((f"h2 {name} {kind}", value, se, *EXPECTED_HSQ[name][kind]))
    if args.exon:
        # As in the paper, exon models reuse the class model's significant genes.
        for name in MODELS:
            estimates, _, _ = fit_heritability(
                root, name, significant[name], by_exon=True
            )
            for kind, (value, se) in estimates.items():
                expected = EXPECTED_EXON_HSQ[name][kind]
                rows.append((f"h2 exon {name} {kind}", value, se, *expected))
    if args.enrichment:
        enrichment = fit_enrichment(
            root, significant["mis-scores-maf"], gene_coef["mis-scores-maf"]
        )
        for annotation, (value, se) in enrichment.items():
            expected = EXPECTED_ENRICHMENT[annotation]
            rows.append((f"enrichment {annotation}", value, se, *expected))
    compare(rows)
    print(f"elapsed {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
