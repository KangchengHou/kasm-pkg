"""Inspect determined solver inputs in dense-oracle tests."""

import functools

import numpy as np
from scipy import sparse


def by_gene(gene_kernels):
    """A covar kernel function from one that returns a single gene's matrices."""

    @functools.wraps(gene_kernels)
    def kernels(frame, **options):
        genes = [
            gene_kernels(gene, **options)
            for gene in frame.partition_by("gene", maintain_order=True)
        ]
        return {
            name: sparse.block_diag(
                [sparse.csr_array(gene[name]) for gene in genes], format="csr"
            )
            for name in genes[0]
        }

    return kernels


def inject_ld(monkeypatch, dataset, ldm_of_gene):
    """Serve every gene's LD from ``ldm_of_gene`` to both LD readers."""
    from kasm.ldm import PanelBlocks

    ldms = [ldm_of_gene(gene) for gene in dataset.genes]
    sizes = [ldm.shape[0] for ldm in ldms]
    if sizes != [dataset.variants_per_gene[gene] for gene in dataset.genes]:
        raise ValueError("injected LD must cover every variant")
    matrices = [ldm._sparse.tocsr() for ldm in ldms]

    def offsets(counts):
        return np.concatenate(([0], np.cumsum(counts))).astype(np.int64)

    blocks = PanelBlocks(
        located=np.concatenate([np.arange(n, dtype=np.int32) for n in sizes]),
        block=np.arange(len(sizes), dtype=np.int32),
        row_offset=offsets(sizes),
        indptr_offset=offsets([n + 1 for n in sizes]),
        nnz_offset=offsets([matrix.nnz for matrix in matrices]),
        indptr=np.concatenate([matrix.indptr for matrix in matrices]).astype(np.int32),
        indices=np.concatenate([matrix.indices for matrix in matrices]).astype(
            np.int32
        ),
        data=np.concatenate([matrix.data for matrix in matrices]).astype(float),
        mean=np.concatenate([ldm._mean for ldm in ldms]).astype(float),
    )
    monkeypatch.setattr(dataset, "load_ldm", ldm_of_gene)
    monkeypatch.setattr(dataset, "_panel_blocks", lambda: blocks)


def extension_designs(base, *, extra_enrich_cols=(), extra_covar_kernels=()):
    from kasm.suffstats import _select_jk_extension

    for kind, names in (("burden", extra_enrich_cols), ("covar", extra_covar_kernels)):
        for name in names:
            extension = getattr(base, kind + "_extensions")[name]
            payload = dict(vars(extension.payload))
            if kind == "burden":
                payload = {
                    key: payload[key]
                    for key in ("total_hsq_weights", "annot_hsq_weights", "annot_het")
                }
                payload.update(annotation=name, total_het=base.total_het)
            yield kind, name, _select_jk_extension(base, extension), payload
