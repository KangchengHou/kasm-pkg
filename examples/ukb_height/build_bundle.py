"""Build the UK Biobank height (Genebass phenotype 50) KASM reproduction bundle.

Runs where the finalized KASM inputs live (``kasm-data/``). Writes:

    sumstats.parquet        Genebass height variant statistics (AF < 0.001)
    variant_annots.parquet  annotations used by the height models, per class
    gene_annots.parquet     BHR gene constraint bin indicators q1..q5
    exome.ldm               UKB in-sample within-gene LD (KASM LDM format)
    README.md               dataset card

Usage::

    uv run python examples/ukb_height/build_bundle.py OUT_DIR [--kasm-data DIR]
"""

from __future__ import annotations

import shutil
from pathlib import Path

import click
import polars as pl

KASM_DATA = "/n/data1/hms/dbmi/oconnor/lab/kangcheng/datasets/exome/kasm-data"
TRAIT = "50NA"
CLASSES = ("missense", "plof", "synonymous")
BURDEN_COLS = ("vep.polyphen", "cadd.EsmScoreMissense", "am.pathogenicity")
ENRICHMENT_COLS = (
    "primaryseq.volume_large_change",
    "primaryseq.hydrophobicity_large_change",
    "primaryseq.charge_large_change",
    "netsurfp.disorder_G5",
    "netsurfp.q3_c",
    "netsurfp.q3_h",
    "netsurfp.q3_e",
    "g2p.transmembrane_uniprot",
    "netsurfp.buried",
    "g2p.intrachain_nonbonded_interaction_pdb",
    "g2p.intrachain_hydrogen_bond_pdb",
    "g2p.intrachain_salt_bridge_pdb",
    "g2p.disulfide_bond_uniprot",
    "g2p.interchain_nonbonded_interaction_pdb",
    "g2p.interchain_hydrogen_bond_pdb",
    "pioneer.PDB",
    "pioneer.HM",
    "pioneer.PIONEER_medium",
    "pioneer.PIONEER_high",
    "pioneer.PIONEER_very_high",
)
GENE_COLS = ("q1", "q2", "q3", "q4", "q5")


def _annotations(path: Path, variant_class: str, variants: pl.Series) -> pl.DataFrame:
    """One class's annotations, restricted to height variants, in source order."""
    query = pl.scan_parquet(path)
    names = query.collect_schema().names()
    columns = ["variant", "gene", "variant_class", "cds_exon", "constant"]
    if variant_class == "missense":
        # Monomer burial: nonmissing, finite NetSurfP RSA strictly below 0.25.
        query = query.with_columns(
            (
                (pl.col("netsurfp.rsa_missing") == 0)
                & pl.col("netsurfp.rsa").is_finite()
                & (pl.col("netsurfp.rsa") < 0.25)
            )
            .fill_null(False)
            .cast(pl.Float64)
            .alias("netsurfp.buried")
        )
        columns += [*BURDEN_COLS, *ENRICHMENT_COLS]
    missing = set(columns) - set(names) - {"netsurfp.buried"}
    if missing:
        raise ValueError(f"{variant_class}: missing columns {sorted(missing)}")
    return (
        query.select(columns)
        .filter(pl.col("variant").is_in(variants.implode()))
        .collect()
    )


@click.command()
@click.argument("out_dir", type=click.Path(path_type=Path))
@click.option("--kasm-data", default=KASM_DATA, type=click.Path(path_type=Path))
def main(out_dir: Path, kasm_data: Path) -> None:
    exwas = kasm_data / "exwas"
    out_dir.mkdir(parents=True, exist_ok=True)

    sumstats = pl.read_parquet(
        exwas / "UKB_EUR" / f"{TRAIT}.parquet",
        columns=["variant", "beta", "se", "af", "n"],
    )
    sumstats.write_parquet(out_dir / "sumstats.parquet")

    annots = pl.concat(
        [
            _annotations(
                exwas / "variant_annots" / f"{c}.parquet", c, sumstats["variant"]
            )
            for c in CLASSES
        ],
        how="diagonal_relaxed",
    )
    if annots["variant"].n_unique() != annots.height:
        raise ValueError("annotation variants must be unique across classes")
    annots.write_parquet(out_dir / "variant_annots.parquet")

    genes = pl.read_parquet(
        kasm_data / "gene_annots" / "bhr_gnomad_v2.parquet",
        columns=["gene", *GENE_COLS],
    )
    genes.write_parquet(out_dir / "gene_annots.parquet")

    shutil.copyfile(exwas / "UKB_EUR" / "exome.ldm", out_dir / "exome.ldm")

    counts = annots.group_by("variant_class").len().sort("variant_class")
    (out_dir / "README.md").write_text(
        CARD.format(
            n_sumstats=f"{sumstats.height:,}",
            n_annots=f"{annots.height:,}",
            class_counts=", ".join(f"{c} {n:,}" for c, n in counts.iter_rows()),
            n_genes=f"{genes.height:,}",
        )
    )
    for path in sorted(out_dir.iterdir()):
        print(f"{path.name}\t{path.stat().st_size / 2**20:.1f} MiB")


CARD = """\
---
license: cc-by-nc-sa-4.0
pretty_name: KASM UK Biobank height reproduction bundle
tags:
- genetics
- rare-variants
- heritability
- exome
---

# KASM UK Biobank height reproduction bundle

Inputs to reproduce the UK Biobank height (Genebass phenotype 50, `50NA`) estimates
of the KASM paper with [kasm-pkg](https://github.com/KangchengHou/kasm-pkg):
rare-variant heritability for missense, pLoF and synonymous variants, and the
enrichment of missense heritability in 20 structural annotations. See `examples/ukb_height/` in kasm-pkg for the script.

**Non-commercial use only.** Several annotations carry non-commercial terms (below);
the bundle as a whole is distributed under CC BY-NC-SA 4.0. UK Biobank-derived data
are also subject to the [UK Biobank access conditions](https://www.ukbiobank.ac.uk/);
do not attempt to re-identify participants.

## Files

| File | Contents |
|---|---|
| `sumstats.parquet` | {n_sumstats} variants: `variant` (`chr:pos:ref:alt`, GRCh38), `beta`, `se`, `af`, `n` |
| `variant_annots.parquet` | {n_annots} variants ({class_counts}) with `gene` (Ensembl ID), `variant_class`, `cds_exon`, `constant`, three missense scores and 20 missense structural annotations |
| `gene_annots.parquet` | {n_genes} genes: `q1`..`q5` gene constraint quintile indicators |
| `exome.ldm` | Within-gene LD for UKB exomes in KASM's LDM format (`kasm.LDMLoader`) |

## Sources

**Summary statistics.** Genebass single-variant association results for standing
height (UK Biobank field 50), from `gs://ukbb-exome-public/500k/results/variant_results.mt`
([Karczewski et al. 2022, *Cell Genomics*](https://doi.org/10.1016/j.xgen.2022.100168)).
Restricted to autosomal missense, pLoF and synonymous variants with AF < 0.001; `beta`
is the Genebass per-allele effect, `se` the Genebass standard error, `af` the Genebass
call-set allele frequency and `n` = 375,630, the height sample size.

**LD.** In-sample within-gene LD from UK Biobank whole-exome sequencing of
about 392,000 white British participants (related individuals included), computed on
the UK Biobank Research Analysis Platform under UK Biobank application 86805. Stored
per gene as the genotype second-moment matrix (allele frequency on the diagonal),
nonzero only for variant pairs observed in a common carrier. No minor allele count
filter is applied.

**Variant annotations.** Structural annotations were mapped to variants through
UniProt canonical residues (the UniProtMissenseSNV build of the KASM paper). Terms
marked unverified have not been confirmed with the provider.

| Columns | Source | Terms |
|---|---|---|
| `cds_exon` | Coding exon index from the gnomAD v4.1 exome gene model | gnomAD (open) |
| `vep.polyphen` | PolyPhen-2 via Ensembl VEP 116 | See Ensembl / PolyPhen-2 |
| `cadd.EsmScoreMissense` | CADD v1.7 ESM-1v missense score ([Schubach et al. 2024](https://doi.org/10.1093/nar/gkad989)) | Free for non-commercial use |
| `am.pathogenicity` | AlphaMissense ([Cheng et al. 2023](https://doi.org/10.1126/science.adg7492)) | CC BY-NC-SA 4.0 |

| `primaryseq.*` | Amino-acid property changes computed from the substitution | This work |
| `netsurfp.*` | NetSurfP-3.0 predictions on UniProt canonical sequences; `netsurfp.buried` is RSA < 0.25 | Unverified; cite [Høie et al. 2022](https://doi.org/10.1093/nar/gkac439) |
| `g2p.*` | Genomics 2 Proteins portal (PDB and UniProt features; Kwon et al. 2024, *Nature Methods*) | Unverified; PDB and UniProt data are CC0 / CC BY 4.0 |
| `pioneer.*` | PIONEER protein–protein interface predictions (Xiong et al. 2022, *Cell*) | Unverified |

`constant` is 1 for every variant. pLoF and synonymous variants carry only `constant`.

**Gene annotations.** `q1`..`q5`: gene constraint bins (quintiles of gnomAD v2.1.1
pLoF observed/expected), from the BHR baseline reference file `ms_baseline_oe5.txt`
([Weiner et al. 2023, *Nature*](https://doi.org/10.1038/s41586-022-05684-z)).

## Citation

If you use these data, cite the KASM preprint
(<https://www.medrxiv.org/content/10.64898/2026.10.16.26365771v1>), Genebass,
UK Biobank, and the annotation sources above.
"""


if __name__ == "__main__":
    main()
