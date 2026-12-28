// Per-gene moments of covar kernels against each gene's LD.
//
// A covar kernel K selects variant pairs within a gene: binary, symmetric,
// zero diagonal. Whether its pairs are listed or come from groups and
// positions, a gene's kernel becomes an order of the gene's variants and each
// variant's partners as runs of consecutive ranks. A product K X is then a
// difference of running sums of X per run, however many pairs the runs hold.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "aligned.hpp"

namespace kasm {

// One covar kernel over the genes of a CovarData, and its gene-major outputs.
struct CovarKernel {
  bool with_indep = false;  // add the diagonal kernel of the variants K pairs
  // Two variants of a gene that share a group (a code, negative for none) pair
  // when their positions p <= q have low <= q - p < high, with high taken at p,
  // unless the pair is listed. In a gene with listed_only, the listed pairs
  // are the kernel. Members of a group must be in the support.
  const int64_t* group = nullptr;       // n_rows
  const double* position = nullptr;     // n_rows
  const double* low = nullptr;          // n_genes
  const double* high = nullptr;         // n_rows
  const bool* support = nullptr;        // n_rows
  const bool* listed_only = nullptr;    // n_genes
  const int64_t* listed_ptr = nullptr;  // n_rows + 1: each variant's listed
  const int32_t* listed_start = nullptr;  // partners, as runs [start, stop)
  const int32_t* listed_stop = nullptr;   // within the gene
  // n_added = 1 + with_indep rows (the diagonal kernel first, K last) and
  // width = n_base + n_added columns.
  double* pair_trace = nullptr;   // n_added x width
  double* trace = nullptr;        // n_added
  double* quadform = nullptr;     // n_added
  double* numerator = nullptr;    // width
  double* denominator = nullptr;  // width
  int64_t* pair_counts = nullptr;
  uint8_t* eligible = nullptr;
};

struct CovarData {
  int n_genes = 0, n_burden = 0, n_diag = 0, n_base = 0;
  int64_t n_rows = 0;  // variants of all genes
  const int64_t* gene_offset = nullptr;  // n_genes + 1
  PanelArrays panel;
  const double* beta = nullptr;
  // Column-major: burden (n_burden, n_rows) and diag (n_diag, n_rows).
  const double* burden = nullptr;
  const double* diag = nullptr;
  // Base kernel of each burden column, cross pair and diagonal column; the
  // independent kernels with their diagonal columns.
  std::vector<int> burden_index, cross_left, cross_right, cross_index, diag_index;
  std::vector<int> independent_index, independent_column;
  std::vector<CovarKernel> kernels;
};

// What is wrong with a kernel in a gene, or null.
struct CovarProblem {
  std::size_t kernel = 0;
  int gene = 0;
  const char* text = nullptr;
};

// Writes every kernel's moments, or stops at the first problem.
CovarProblem covar_moments(const CovarData& data);

}  // namespace kasm
