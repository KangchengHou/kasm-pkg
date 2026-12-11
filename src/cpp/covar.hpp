// Per-gene moments of one sparse covar kernel against each gene's LD.
//
// A covar kernel K selects variant pairs within a gene: binary, symmetric,
// zero diagonal. With the gene's LD R = D S D - m m' (aligned.hpp), its
// burden design U and diagonal kernel weights W, the gene's moments are the
// trace tr(K R), the quadratic form b'Kb, the pair traces of K with itself
// and with every base kernel, and the weights that project a fit onto the
// pair covariance (numerator) and variance (denominator). With with_indep, a
// diagonal kernel on the variants that K pairs is added before K.
#pragma once

#include <cstdint>
#include <vector>

#include "aligned.hpp"

namespace kasm {

struct CovarData {
  int n_genes = 0, n_burden = 0, n_diag = 0, n_base = 0;
  int64_t n_rows = 0;  // variants of all genes
  bool with_indep = false;
  const int64_t* gene_offset = nullptr;  // n_genes + 1
  PanelArrays panel;
  const double* beta = nullptr;
  // Column-major: burden (n_burden, n_rows) and diag (n_diag, n_rows).
  const double* burden = nullptr;
  const double* diag = nullptr;
  // K's rows for every variant: global offsets (n_rows + 1), gene-local columns.
  const int64_t* kernel_indptr = nullptr;
  const int32_t* kernel_indices = nullptr;
  // Base kernel of each burden column, cross pair and diagonal column; the
  // independent kernels with their diagonal columns.
  std::vector<int> burden_index, cross_left, cross_right, cross_index, diag_index;
  std::vector<int> independent_index, independent_column;
  // Gene-major outputs, n_added = 1 + with_indep rows (the added diagonal
  // kernel first, K last) and width = n_base + n_added columns.
  double* pair_trace = nullptr;   // n_added x width
  double* trace = nullptr;        // n_added
  double* quadform = nullptr;     // n_added
  double* numerator = nullptr;    // width
  double* denominator = nullptr;  // width
  int64_t* pair_counts = nullptr;
  uint8_t* eligible = nullptr;
};

void covar_moments(const CovarData& data);

}  // namespace kasm
