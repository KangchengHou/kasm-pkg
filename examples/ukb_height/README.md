# UK Biobank height example

Reproduces the KASM paper's rare-variant heritability estimates for UK Biobank height
(Genebass phenotype 50) from public summary statistics, functional annotations and
in-sample LD hosted on Hugging Face (`khou97/kasm-ukb-height`, non-commercial use).

```bash
uv run reproduce.py                 # heritability: missense, pLoF, synonymous
uv run reproduce.py --exon          # also exon-grouped models
uv run reproduce.py --enrichment    # also 20 missense structural enrichments
```

`uv` installs kasm-pkg and huggingface_hub from the script's inline metadata and
downloads the bundle (about 240 MB) to the Hugging Face cache. Use
`--local-dir DIR` for a bundle already on disk.

The dataset is private for now: after access is granted, log in once with
`hf auth login`.

## Models

As in the paper, each variant class gets one model: burden kernels on `constant`
(plus PolyPhen-2, CADD ESM-1v and AlphaMissense scores for missense), each split by
three MAF bins (<1e-5, 1e-5–1e-4, >1e-4), gene constraint bins `q1`..`q5` and
MAF-binned overdispersion. Genes with burden_1d p < 0.05 / n_genes are fitted as
fixed effects; the rest are fitted as random effects with 100 jackknife blocks over
genes; the mixed estimate sums the two. `--exon` refits each class with variants grouped
by coding exon (`cds_exon`) within genes, keeping the class's significant genes.
Enrichments use the missense model's random
fit on subthreshold genes.

## Runtime

Single thread on one O2 compute node: heritability about 2 minutes and 3 GB of memory;
`--exon` adds about 3 minutes; `--enrichment` adds about 11 minutes and needs about
20 GB of memory.

## Expected output

`uv run reproduce.py --exon` (the `--enrichment` rows follow the same layout):

```text
┌───────────────────────────────┬──────────┬──────────┬──────────┬──────────┬───────────┬───────────┐
│ quantity                      ┆ estimate ┆ se       ┆ paper    ┆ paper_se ┆ diff      ┆ se_diff   │
╞═══════════════════════════════╪══════════╪══════════╪══════════╪══════════╪═══════════╪═══════════╡
│ h2 mis-scores-maf random      ┆ 0.018752 ┆ 0.001374 ┆ 0.018752 ┆ 0.001374 ┆ -0.000000 ┆ -0.000000 │
│ h2 mis-scores-maf fixed       ┆ 0.012325 ┆ 0.000378 ┆ 0.012325 ┆ 0.000378 ┆ 0.000000  ┆ 0.000000  │
│ h2 mis-scores-maf mixed       ┆ 0.031077 ┆ 0.001425 ┆ 0.031077 ┆ 0.001425 ┆ -0.000000 ┆ -0.000000 │
│ h2 lof-maf random             ┆ 0.012442 ┆ 0.001034 ┆ 0.012442 ┆ 0.001034 ┆ -0.000000 ┆ 0.000000  │
│ h2 lof-maf fixed              ┆ 0.008155 ┆ 0.000298 ┆ 0.008155 ┆ 0.000298 ┆ 0.000000  ┆ 0.000000  │
│ h2 lof-maf mixed              ┆ 0.020597 ┆ 0.001076 ┆ 0.020597 ┆ 0.001076 ┆ -0.000000 ┆ 0.000000  │
│ h2 syn-maf random             ┆ 0.001906 ┆ 0.000829 ┆ 0.001906 ┆ 0.000829 ┆ -0.000000 ┆ -0.000000 │
│ h2 syn-maf fixed              ┆ 0.000066 ┆ 0.000027 ┆ 0.000066 ┆ 0.000027 ┆ 0.000000  ┆ 0.000000  │
│ h2 syn-maf mixed              ┆ 0.001972 ┆ 0.000829 ┆ 0.001972 ┆ 0.000829 ┆ -0.000000 ┆ -0.000000 │
│ h2 exon mis-scores-maf random ┆ 0.030032 ┆ 0.002494 ┆ 0.030032 ┆ 0.002494 ┆ -0.000000 ┆ 0.000000  │
│ h2 exon mis-scores-maf fixed  ┆ 0.020822 ┆ 0.000574 ┆ 0.020822 ┆ 0.000574 ┆ 0.000000  ┆ 0.000000  │
│ h2 exon mis-scores-maf mixed  ┆ 0.050854 ┆ 0.002559 ┆ 0.050854 ┆ 0.002559 ┆ -0.000000 ┆ 0.000000  │
│ h2 exon lof-maf random        ┆ 0.013270 ┆ 0.001570 ┆ 0.013270 ┆ 0.001570 ┆ -0.000000 ┆ -0.000000 │
│ h2 exon lof-maf fixed         ┆ 0.009452 ┆ 0.000343 ┆ 0.009452 ┆ 0.000343 ┆ 0.000000  ┆ 0.000000  │
│ h2 exon lof-maf mixed         ┆ 0.022722 ┆ 0.001607 ┆ 0.022722 ┆ 0.001607 ┆ -0.000000 ┆ -0.000000 │
│ h2 exon syn-maf random        ┆ 0.000435 ┆ 0.001351 ┆ 0.000435 ┆ 0.001351 ┆ -0.000000 ┆ 0.000000  │
│ h2 exon syn-maf fixed         ┆ 0.000062 ┆ 0.000029 ┆ 0.000062 ┆ 0.000029 ┆ 0.000000  ┆ 0.000000  │
│ h2 exon syn-maf mixed         ┆ 0.000497 ┆ 0.001351 ┆ 0.000497 ┆ 0.001351 ┆ -0.000000 ┆ 0.000000  │
└───────────────────────────────┴──────────┴──────────┴──────────┴──────────┴───────────┴───────────┘
max relative difference: estimate 8.5e-08, SE 3.1e-06
```

`diff` is the reproduced estimate minus the paper's value. The paper used an earlier
internal version of the package with a different quadratic-program solver for gene
coefficients, so estimates agree to solver tolerance rather than bit for bit.

## Rebuilding the bundle

`build_bundle.py` assembles the bundle from the finalized KASM inputs; it needs
access to the original UK Biobank LD and is kept for provenance.
