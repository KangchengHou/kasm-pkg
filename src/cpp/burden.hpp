// Total per-gene burden chi-square for learning one-dimensional burden weights.
#pragma once

namespace kasm {

// For the weight vector w, the total
// f(w) = sum_g (w'b_g)^2 / d_g with d_g = max(w'G_g w, rtol * sum_i G_g,ii w_i^2),
// its gradient (B) and its Hessian (B x B, row-major). A gene on the floor
// takes the floor's derivatives. beta is n_genes x B row-major; packed holds
// each G_g's upper triangle row by row, B (B + 1) / 2 values per gene.
void burden_derivatives(const double* beta, const double* packed, int n_genes, int B,
                        const double* w, double rtol, double* value, double* gradient,
                        double* hessian);

}  // namespace kasm
