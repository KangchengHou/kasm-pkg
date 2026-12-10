// Total per-gene burden chi-square for learning one-dimensional burden weights.
#pragma once

namespace kasm {

// For each of n_weights weight vectors w (rows of weights),
// f(w) = sum_g (w'b_g)^2 / max(w'G_g w, rtol * sum_i G_g,ii w_i^2) and its
// gradient. beta is n_genes x B row-major; packed holds each G_g's upper
// triangle row by row, B (B + 1) / 2 values per gene. Several weight vectors
// share one pass over the genes. Each value is computed the same way whatever
// n_weights and n_threads are.
void burden_chisq(const double* beta, const double* packed, int n_genes, int B,
                  const double* weights, int n_weights, double rtol, int n_threads,
                  double* values, double* gradients);

}  // namespace kasm
