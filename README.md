# KASM (Kernel Allelic Series Model)

[![Tests](https://img.shields.io/github/actions/workflow/status/KangchengHou/kasm-pkg/tests.yml?branch=main&label=Tests&logo=github&style=flat-square)](https://github.com/KangchengHou/kasm-pkg/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/kasm-pkg?label=PyPI&logo=pypi&logoColor=white&style=flat-square)](https://pypi.org/project/kasm-pkg/)
[![Python](https://img.shields.io/pypi/pyversions/kasm-pkg?label=Python&logo=python&logoColor=white&style=flat-square)](https://pypi.org/project/kasm-pkg/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](https://github.com/KangchengHou/kasm-pkg/blob/main/LICENSE)
[![Documentation](https://img.shields.io/badge/Documentation-DOCS.md-blue?style=flat-square)](https://github.com/KangchengHou/kasm-pkg/blob/main/DOCS.md)

KASM is a method that integrates functional annotations to form a covariance
kernel describing how allelic effects within a gene covary. Using data from
exome association studies, KASM estimates the heritability of rare protein
coding variants, its enrichment in structural and functional annotations, and
the concordance of effects between pairs of variants. [Our preprint](https://www.medrxiv.org/content/10.64898/2026.10.16.26365771v1)
describes the methodology and applications in detail.

## Installation

```bash
pip install kasm-pkg   # or: uv add kasm-pkg
```

KASM requires Python >= 3.12 and depends on NumPy, SciPy, Polars (>= 1.30) and Clarabel (>= 0.11.1). It is tested on Linux with Python 3.12–3.14. Prebuilt wheels cover Linux (x86_64 and arm64, glibc) for Python 3.12 and later; other platforms build KASM's C++ core from source, which needs a C++17 compiler (on a Mac, first run `xcode-select --install`). If conda is active and the build finds no compiler, use `env -u CC -u CXX pip install kasm-pkg`.

## Quick start

Running KASM on real data takes a few lines of code and runs on a laptop. Here is an example to estimate missense heritability for height and its enrichment in 20 structural and functional annotations using [Genebass summary statistics and annotations](https://huggingface.co/datasets/kasm-pkg/genebass-height). After `pip install kasm-pkg huggingface_hub`, it takes ~30 seconds and 5 GB of memory.

```python
import kasm
import polars as pl
from huggingface_hub import snapshot_download

root = snapshot_download("kasm-pkg/genebass-height", repo_type="dataset")
scores = ["constant", "polyphen", "esm", "alphamissense"]
annots = [
    # Primary sequence
    "volume_change",
    "hydrophobicity_change",
    "charge_reversal",
    # Secondary motif
    "disordered",
    "coil",
    "helix",
    "sheet",
    "transmembrane",
    # Tertiary folding
    "buried",
    "intra_nonbonded",
    "intra_hbond",
    "salt_bridge",
    "disulfide",
    # Protein complex
    "inter_nonbonded",
    "inter_hbond",
    "interface_pdb",
    "interface_homology",
    "pioneer_medium",
    "pioneer_high",
    "pioneer_very_high",
]
variants = (
    pl.scan_parquet(f"{root}/variants.parquet")
    .filter(pl.col("variant_class") == "missense")
    .collect()
)
dataset = kasm.Dataset(
    variants.select("variant", "gene", "beta", "se", "af", *scores, *annots),
    gene_df=pl.read_parquet(f"{root}/genes.parquet"),
    beta_col="beta",
    se_col="se",
    sample_size=variants["n"][0],
    ldm=f"{root}/exome.ldm",
)
model = kasm.Model(
    dataset,
    kasm.KernelOptions(
        maf_col="af",
        maf_bins={"ultrarare": (0, 1e-5), "rare": (1e-5, 1e-4), "lf": (1e-4, 1)},
        gene_annot_cols=["q1", "q2", "q3", "q4", "q5"],
        burden_cols=scores,
        burden_by_maf=True,
        overdispersion_cols=["constant"],
        overdispersion_by_maf=True,
    ),
).compute_suffstats(extra_enrich_cols=annots)

# Significant genes (burden test, Bonferroni) enter as fixed effects.
tests = model.compute_gene_pvalue(method="burden_1d")
signif = tests.filter(pl.col("pvalue") < 0.05 / len(tests))["gene"].to_list()
random_fit = kasm.fit_random_effects(model, exclude_genes=signif)
fixed_fit = kasm.fit_fixed_effects(model, include_genes=signif, method="burden")
hsq, hsq_se = kasm.combine_mixed_effects(random_fit=random_fit, fixed_fit=fixed_fit)
print(f"missense h2 = {hsq:.4f} (SE {hsq_se:.4f})")  # 0.0311 (SE 0.0014)

# Enrichment of missense h2 in 20 structural annotations: random effects on
# subthreshold genes, fixed effects on significant genes.
coef = random_fit.gene_coef_dict
rows = []
for a in annots:
    _, random = kasm.fit_random_effects(model, extra_enrich_col=a, init_gene_coef=coef)
    _, fixed = kasm.fit_fixed_effects(model, extra_enrich_col=a, include_genes=signif)
    rows.append(
        [
            a,
            random.enrichment(),
            random.enrichment_se(),
            fixed.enrichment(),
            fixed.enrichment_se(),
        ]
    )
columns = ["annotation", "random", "random_se", "fixed", "fixed_se"]
with pl.Config(tbl_rows=-1, float_precision=2):
    print(pl.DataFrame(rows, schema=columns, orient="row"))
# interface_pdb: random 3.73 (SE 0.55), fixed 3.58 (SE 0.32)
# buried: random 2.41 (SE 0.15), fixed 2.35 (SE 0.07)
# disordered: random 0.24 (SE 0.13), fixed 0.54 (SE 0.05)
```

Try something else: for pLoF or synonymous variants, filter `variant_class` to `plof` or `synonymous` and set `scores = ["constant"]` and `annots = []`, because the other columns are for missense variants only; exon-grouped models add `cds_exon` and `within_gene_group_col="cds_exon"`.

## Usage

To run KASM on your own data:

1. **Input.** A Polars table with one row per variant: a `chr:pos:ref:alt`
   variant ID, its gene, the effect estimate and its SE, allele frequency, and
   annotation columns used as burden weights. Wrap it in `kasm.Dataset`, with
   the GWAS sample size and, optionally, per-gene LD matrices via `ldm`, which
   `kasm.write_ldm` computes from genotypes.
2. **Kernel options.** Declare kernels with `kasm.KernelOptions` (burden columns, MAF
   bins, overdispersion, independent and within-gene kernels) and bind them
   with `kasm.Model(dataset, options).compute_suffstats()`.
3. **Fit.** `kasm.fit_random_effects` estimates heritability, kernel
   coefficients and jackknife SEs; `kasm.fit_fixed_effects` fits significant
   genes as fixed effects. Enrichment and effect concordance (covar) build on
   these fits.

The [documentation](https://github.com/KangchengHou/kasm-pkg/blob/main/DOCS.md)
covers each step, with examples on a 50-gene dataset.

## Development

Contributions are welcome: open an
[issue](https://github.com/KangchengHou/kasm-pkg/issues) for bugs and
questions, or a pull request for fixes and features.

```bash
git clone https://github.com/KangchengHou/kasm-pkg.git
cd kasm-pkg
uv run --extra dev pre-commit install
uv run --extra dev pytest
```

The Python package is in `src/kasm/`. Its numerical core, the private module
`kasm._core`, is C++17 in `src/cpp/`, built with
[nanobind](https://github.com/wjakob/nanobind) and scikit-build-core, so a
source install needs a C++17 compiler; the build fetches CMake if needed.

Linux kernels without the CVE-2026-97945 fix can zero polars data; set `_RJEM_MALLOC_CONF=muzzy_decay_ms:0` ([polars#29061](https://github.com/pola-rs/polars/issues/29061)).
