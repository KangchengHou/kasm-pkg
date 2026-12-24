// Per-gene moments of sparse covar kernels against each gene's LD.
//
// A covar kernel K selects variant pairs within a gene: binary, symmetric,
// zero diagonal. With the gene's LD R = D S D - m m' (aligned.hpp), its
// burden design U and diagonal kernel weights W, the gene's moments are the
// trace tr(K R), the quadratic form b'Kb, the pair traces of K with itself
// and with every base kernel, and the weights that project a fit onto the
// pair covariance (numerator) and variance (denominator). With with_indep, a
// diagonal kernel on the variants that K pairs is added before K.
//
// A gene's K is either its stored rows or, for a grouped gene, every pair of
// variants that share a group less its stored rows, so that near-complete
// kernels cost a pass over the LD rather than over their pairs. A split
// grouped gene pairs only the variants of a group that its subgroups keep
// apart, and a window kernel's grouped gene only those whose positions lie
// within its window of each other. Every kernel of a gene shares one
// alignment of its LD and designs.
#pragma once

#include <cstdint>
#include <vector>

#include "aligned.hpp"

namespace kasm {

// One covar kernel over the genes of a CovarData, and its outputs.
struct CovarKernel {
  bool with_indep = false;
  // K's rows for every variant: global offsets (n_rows + 1), gene-local columns.
  const int64_t* indptr = nullptr;
  const int32_t* indices = nullptr;
  // Optional: grouped marks grouped genes (n_genes), and group holds each
  // variant's group within its gene, 0 .. G - 1, or -1 (n_rows). subgroup,
  // also optional, splits a grouped gene whose members all have a
  // subgroup, each inside one group; other rows hold -1 (n_rows).
  const uint8_t* grouped = nullptr;
  const int32_t* group = nullptr;
  const int32_t* subgroup = nullptr;
  // Optional, with groups and no subgroups, for a window kernel (n_rows
  // each): a grouped gene pairs two variants of a group at positions
  // p <= q when start <= q < reach of the one at p, the earlier in order.
  // order lists each grouped gene's members by group, position and reach,
  // with reach nondecreasing along each group, then -1.
  const double* position = nullptr;
  const double* start = nullptr;
  const double* reach = nullptr;
  const int32_t* order = nullptr;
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

void covar_moments(const CovarData& data);

// The first check a covar kernel fails, in the order they are made.
enum KernelFailure : int {
  kKernelValid = 0,
  kOutsideGene,
  kNotFinite,
  kNegative,
  kNotBinary,
  kOnDiagonal,
  kAsymmetric,
  kOutsideSupport,
  kOutsideGroups,
  kPairsInGroups,
  kOutsideWindow,
  kWindowOrder,
};

struct KernelCheck {
  int failure = kKernelValid;
  int64_t row = -1;  // the row it was found in
};

// A covar kernel's rows over consecutive genes, as the caller's CSR arrays:
// 32- or 64-bit row offsets (rows + 1) into the 32- or 64-bit columns and
// the values. Columns count from first_column, the column of the first row.
struct KernelRows {
  const void* indptr = nullptr;
  const void* indices = nullptr;
  const double* data = nullptr;
  bool wide_indptr = false, wide_indices = false;
  int64_t first_column = 0;

  int64_t offset(int64_t i) const {
    return wide_indptr ? static_cast<const int64_t*>(indptr)[i]
                       : static_cast<const int32_t*>(indptr)[i];
  }
  // Entry t's column, counted from the first row's.
  int64_t column(int64_t t) const {
    return (wide_indices ? static_cast<const int64_t*>(indices)[t]
                         : static_cast<const int32_t*>(indices)[t]) -
           first_column;
  }
};

// One covar kernel over consecutive genes: each gene's stored rows, its
// minus rows if it is grouped and its pairs rows otherwise, with columns
// sorted, duplicates summed and zeros dropped into out_indptr (offsets over
// all the genes' rows) and out_indices (gene-local columns). A kernel must
// be binary and symmetric with a zero diagonal, inside its gene and on rows
// that support marks. Without grouped, every gene stores its pairs. With
// grouped (n_genes), minus and group (rows), a grouped gene's members must
// be on supported rows, its minus pairs inside its groups and, with
// subgroup (rows), apart in its subgroups; it has no pairs, and a gene that
// is not grouped no minus pairs. A window kernel's (position, start and
// reach, rows) minus pairs must be inside its window, and the reach of a
// group's members must not decrease with their position; out_order (rows)
// then lists each grouped gene's members as CovarKernel's order does. Stops
// at the first failure.
KernelCheck covar_kernel_pattern(int n_genes, const int64_t* gene_offset, const KernelRows& pairs,
                                 const KernelRows* minus, const uint8_t* support,
                                 const uint8_t* grouped, const int32_t* group,
                                 const int32_t* subgroup, const double* position,
                                 const double* start, const double* reach,
                                 std::vector<int64_t>& out_indptr,
                                 std::vector<int32_t>& out_indices,
                                 std::vector<int32_t>& out_order);

}  // namespace kasm
