#include "burden.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace kasm {

void burden_derivatives(const double* beta, const double* packed, int n_genes, int B,
                        const double* w, double rtol, double* value, double* gradient,
                        double* hessian) {
  const int P = B * (B + 1) / 2;
  // Sums over genes: f, sum r b, sum r^2 u, the packed sums of (2 / d) v v'
  // and of r^2 G off the floor, and r^2 rtol diag(G) on it.
  double total = 0.0;
  std::vector<double> score(B, 0.0), pulled(B, 0.0), outer(P, 0.0), curvature(P, 0.0),
      floor_curvature(B, 0.0), u(B), v(B);
  for (int g = 0; g < n_genes; ++g) {
    const double* b = beta + static_cast<std::size_t>(g) * B;
    const double* c = packed + static_cast<std::size_t>(g) * P;
    // u = G w: packed row i holds G[i][i..B), so it adds a dot product to u_i
    // and its transpose to u_j for j > i.
    std::fill(u.begin(), u.end(), 0.0);
    double floor = 0.0;
    for (int i = 0, k = 0; i < B; k += B - i, ++i) {
      const double* row = c + k;
      double dot = 0.0;
      for (int j = i; j < B; ++j) dot += row[j - i] * w[j];
      for (int j = i + 1; j < B; ++j) u[j] += row[j - i] * w[i];
      u[i] += dot;
      floor += row[0] * w[i] * w[i];
    }
    floor *= rtol;
    double variance = 0.0, projected = 0.0;
    for (int i = 0; i < B; ++i) {
      variance += u[i] * w[i];
      projected += b[i] * w[i];
    }
    const bool on_floor = variance < floor;
    if (on_floor) {
      variance = floor;
      for (int i = 0, k = 0; i < B; k += B - i, ++i) u[i] = rtol * c[k] * w[i];
    }
    // w lies on columns where this gene has no variance at all, and so no
    // score: the gene says nothing about w.
    if (!(variance > 0.0)) continue;
    const double ratio = projected / variance;
    const double squared = ratio * ratio;
    const double inverse = 2.0 / variance;
    total += projected * ratio;
    for (int i = 0; i < B; ++i) {
      score[i] += ratio * b[i];
      pulled[i] += squared * u[i];
      v[i] = b[i] - 2.0 * ratio * u[i];
    }
    for (int i = 0, k = 0; i < B; k += B - i, ++i) {
      const double vi = inverse * v[i];
      for (int j = i; j < B; ++j) outer[k + j - i] += vi * v[j];
    }
    if (on_floor) {
      for (int i = 0, k = 0; i < B; k += B - i, ++i) floor_curvature[i] += squared * rtol * c[k];
    } else {
      for (int k = 0; k < P; ++k) curvature[k] += squared * c[k];
    }
  }
  *value = total;
  for (int i = 0; i < B; ++i) gradient[i] = 2.0 * (score[i] - pulled[i]);
  // Hessian: sum (2 / d) v v' - 2 r^2 G, with rtol diag(G) on the floor.
  for (int i = 0, k = 0; i < B; ++i)
    for (int j = i; j < B; ++j, ++k) {
      double entry = outer[k] - 2.0 * curvature[k];
      if (j == i) entry -= 2.0 * floor_curvature[i];
      hessian[static_cast<std::size_t>(i) * B + j] = entry;
      hessian[static_cast<std::size_t>(j) * B + i] = entry;
    }
}

}  // namespace kasm
