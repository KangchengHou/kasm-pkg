// One pass over every gene's LD block for the per-gene sufficient statistics.
//
// Each gene's scaled LD matrix is R = D S D - m m' with S sparse (the stored
// panel block, aligned to the gene's variants) and m = D v the scaled
// rank-one mean term. Every burden or cross kernel is a sum, over within-gene
// partitions e, of rank-one terms built from design columns, so all moments
// follow from the partition blocks C_ab[e, f] = U_a,e' R U_b,f of the design
// columns, and diagonal kernels from per-variant products. Partition blocks
// are stored only where S links the two partitions; elsewhere they equal the
// rank-one part -a_a[e] a_b[f] with a = U' m per partition.
#pragma once

#include <cstdint>
#include <vector>

namespace kasm {

// A kernel layout expressed over the sweep's design columns.
struct SweepKernels {
  int K = 0;
  std::vector<int> kind;  // 0 low rank, 1 heritable diagonal, 2 overdispersion diagonal
  std::vector<int> p, q;  // low rank: design columns; diagonal: p is the diagonal weight column
  std::vector<double> c;  // low rank multiplier: 1 for burden, 2 for cross kernels
};

// One output family: the base statistics (rows empty: full packed pair
// traces) or one burden extension (pair rows for its new kernels only).
struct SweepTarget {
  SweepKernels kernels;
  std::vector<int> rows;        // extension kernels whose pair rows are written
  std::vector<int> columns;     // kernels of each written extension pair row
  std::vector<int> burden;      // design column of each burden position
  std::vector<int> new_burden;  // extension burden positions whose gram rows are written
  int annotation = -1;          // annotation column for attribution weights, -1 for none
  // Gene-major outputs; a null pointer skips the output.
  double* pair = nullptr;
  double* trace = nullptr;
  double* quad = nullptr;
  double* gram = nullptr;
  double* beta = nullptr;
  double* total_weights = nullptr;
  double* annot_weights = nullptr;
  double* annot_het = nullptr;
};

struct SweepData {
  int n_genes = 0, n_cols = 0, n_diag = 0, n_annot = 0;
  int64_t n_rows = 0;  // variants of all genes
  const int64_t* gene_offset = nullptr;  // n_genes + 1 rows of the per-variant arrays
  const int32_t* located = nullptr;      // panel row of each variant, -1 off the panel
  const double* scale = nullptr;
  const double* beta = nullptr;
  // Column-major: design (n_cols, n_rows), diag (n_diag, n_rows) and
  // annotation (n_annot, n_rows), each column contiguous.
  const double* design = nullptr;
  const int32_t* owner = nullptr;     // per design column: -1 base, else its extension
  const int32_t* partition = nullptr;  // per variant, gene-local codes; null for none
  const double* diag = nullptr;
  const double* annotation = nullptr;
  // Panel chunks of these genes: rows [row_offset[g], row_offset[g + 1]) of
  // mean, indptr from indptr_offset[g], entries from nnz_offset[g].
  const int64_t* row_offset = nullptr;
  const int64_t* indptr_offset = nullptr;
  const int64_t* nnz_offset = nullptr;
  const int32_t* indptr = nullptr;
  const int32_t* indices = nullptr;
  const double* data = nullptr;
  const double* mean = nullptr;
  double* total_het = nullptr;  // per gene
  double* r_diag = nullptr;     // per variant: the scaled LD diagonal
};

// Compute every target for every gene. trace_only skips pair traces,
// quadratic forms and grams. Genes are independent, so threads change only
// the wall time, never a result.
void gene_sweep(const SweepData& data, std::vector<SweepTarget>& targets, bool trace_only,
                int n_threads);

// Within each gene, the panel row whose key equals each requested key (the
// last such row), or -1. Returns the first gene with a repeated requested
// key, or -1. Gene g owns keys [offset[g], offset[g + 1]) on either side.
int match_gene_keys(const uint64_t* panel, const int64_t* panel_offset, const uint64_t* requested,
                    const int64_t* requested_offset, int n_genes, int32_t* located);

}  // namespace kasm
