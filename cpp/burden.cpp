#include "burden.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <thread>
#include <vector>

#include "linalg.hpp"

namespace kasm {
namespace {

// Genes are summed in fixed chunks, then the chunks in order, so results do
// not depend on the number of threads.
constexpr int kChunk = 512;

struct Direction {
  std::vector<double> q, floor_weight;  // packed w w' (off-diagonals doubled), rtol w^2
};

// Relative floor: keeps the ratio bounded for near-singular directions. A
// NaN variance propagates, as numpy.maximum does.
inline double floored(double variance, double floor) {
  return variance < floor ? floor : variance;
}

// Partial sums of one chunk for one weight vector: value, score (B), moment (P).
KASM_HOT void chunk_sums(const double* beta, const double* packed, const double* diag, int g0,
                         int g1, int B, const double* weights, const Direction& d, double* out) {
  const int P = B * (B + 1) / 2;
  double* score = out + 1;
  double* moment = out + 1 + B;
  const double* q = d.q.data();
  const double* fw = d.floor_weight.data();
  double value = 0.0;
  int g = g0;
  // Four genes at a time: independent chains instead of long reductions.
  for (; g + 4 <= g1; g += 4) {
    const double* b0 = beta + static_cast<std::size_t>(g) * B;
    const double* b1 = b0 + B;
    const double* b2 = b1 + B;
    const double* b3 = b2 + B;
    const double* d0 = diag + static_cast<std::size_t>(g) * B;
    const double* d1 = d0 + B;
    const double* d2 = d1 + B;
    const double* d3 = d2 + B;
    const double* c0 = packed + static_cast<std::size_t>(g) * P;
    const double* c1 = c0 + P;
    const double* c2 = c1 + P;
    const double* c3 = c2 + P;
    double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0, f0 = 0.0, f1 = 0.0, f2 = 0.0, f3 = 0.0;
#pragma omp simd reduction(+ : t0, t1, t2, t3, f0, f1, f2, f3)
    for (int i = 0; i < B; ++i) {
      t0 += b0[i] * weights[i];
      t1 += b1[i] * weights[i];
      t2 += b2[i] * weights[i];
      t3 += b3[i] * weights[i];
      f0 += d0[i] * fw[i];
      f1 += d1[i] * fw[i];
      f2 += d2[i] * fw[i];
      f3 += d3[i] * fw[i];
    }
    double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0;
#pragma omp simd reduction(+ : v0, v1, v2, v3)
    for (int k = 0; k < P; ++k) {
      v0 += c0[k] * q[k];
      v1 += c1[k] * q[k];
      v2 += c2[k] * q[k];
      v3 += c3[k] * q[k];
    }
    const double r0 = t0 / floored(v0, f0), r1 = t1 / floored(v1, f1);
    const double r2 = t2 / floored(v2, f2), r3 = t3 / floored(v3, f3);
    value += t0 * r0;
    value += t1 * r1;
    value += t2 * r2;
    value += t3 * r3;
#pragma omp simd
    for (int i = 0; i < B; ++i) score[i] += r0 * b0[i] + r1 * b1[i] + r2 * b2[i] + r3 * b3[i];
    const double w0 = r0 * r0, w1 = r1 * r1, w2 = r2 * r2, w3 = r3 * r3;
#pragma omp simd
    for (int k = 0; k < P; ++k) moment[k] += w0 * c0[k] + w1 * c1[k] + w2 * c2[k] + w3 * c3[k];
  }
  for (; g < g1; ++g) {
    const double* b = beta + static_cast<std::size_t>(g) * B;
    const double* dg = diag + static_cast<std::size_t>(g) * B;
    const double* c = packed + static_cast<std::size_t>(g) * P;
    double t = 0.0, f = 0.0, variance = 0.0;
#pragma omp simd reduction(+ : t, f)
    for (int i = 0; i < B; ++i) {
      t += b[i] * weights[i];
      f += dg[i] * fw[i];
    }
#pragma omp simd reduction(+ : variance)
    for (int k = 0; k < P; ++k) variance += c[k] * q[k];
    const double r = t / floored(variance, f);
    value += t * r;
#pragma omp simd
    for (int i = 0; i < B; ++i) score[i] += r * b[i];
    const double w = r * r;
#pragma omp simd
    for (int k = 0; k < P; ++k) moment[k] += w * c[k];
  }
  out[0] = value;
}

}  // namespace

void burden_chisq(const double* beta, const double* packed, int n_genes, int B,
                  const double* weights, int n_weights, double rtol, int n_threads,
                  double* values, double* gradients) {
  const int P = B * (B + 1) / 2;
  const int width = 1 + B + P;
  std::vector<Direction> directions(n_weights);
  for (int m = 0; m < n_weights; ++m) {
    const double* w = weights + static_cast<std::size_t>(m) * B;
    Direction& d = directions[m];
    d.q.resize(P);
    d.floor_weight.resize(B);
    for (int i = 0, k = 0; i < B; ++i)
      for (int j = i; j < B; ++j, ++k) d.q[k] = (i == j ? 1.0 : 2.0) * w[i] * w[j];
    for (int i = 0; i < B; ++i) d.floor_weight[i] = rtol * w[i] * w[i];
  }
  // Each gene's covariance diagonal, contiguous, for the variance floor.
  std::vector<double> diag(static_cast<std::size_t>(n_genes) * B);
  for (int g = 0; g < n_genes; ++g)
    for (int i = 0, k = 0; i < B; k += B - i, ++i)
      diag[static_cast<std::size_t>(g) * B + i] = packed[static_cast<std::size_t>(g) * P + k];
  const int n_chunks = (n_genes + kChunk - 1) / kChunk;
  std::vector<double> partial(static_cast<std::size_t>(n_chunks) * n_weights * width, 0.0);
  auto work = [&](int chunk) {
    const int g0 = chunk * kChunk, g1 = std::min(n_genes, g0 + kChunk);
    // Weight vectors inside the chunk loop: the chunk's data stays in cache.
    for (int m = 0; m < n_weights; ++m)
      chunk_sums(beta, packed, diag.data(), g0, g1, B, weights + static_cast<std::size_t>(m) * B,
                 directions[m], &partial[(static_cast<std::size_t>(chunk) * n_weights + m) * width]);
  };
  n_threads = std::max(1, std::min(n_threads, n_chunks));
  if (n_threads == 1) {
    for (int chunk = 0; chunk < n_chunks; ++chunk) work(chunk);
  } else {
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < n_threads; ++t)
      pool.emplace_back([&] {
        for (int chunk; (chunk = next.fetch_add(1)) < n_chunks;) work(chunk);
      });
    for (auto& thread : pool) thread.join();
  }
  std::vector<double> total(width);
  for (int m = 0; m < n_weights; ++m) {
    std::fill(total.begin(), total.end(), 0.0);
    for (int chunk = 0; chunk < n_chunks; ++chunk) {
      const double* p = &partial[(static_cast<std::size_t>(chunk) * n_weights + m) * width];
      for (int k = 0; k < width; ++k) total[k] += p[k];
    }
    const double* w = weights + static_cast<std::size_t>(m) * B;
    const double* score = total.data() + 1;
    const double* moment = score + B;
    double* gradient = gradients + static_cast<std::size_t>(m) * B;
    // gradient = 2 (sum_g r_g b_g - (sum_g r_g^2 G_g) w).
    for (int i = 0; i < B; ++i) gradient[i] = score[i];
    for (int i = 0, k = 0; i < B; ++i)
      for (int j = i; j < B; ++j, ++k) {
        gradient[i] -= moment[k] * w[j];
        if (j != i) gradient[j] -= moment[k] * w[i];
      }
    for (int i = 0; i < B; ++i) gradient[i] *= 2.0;
    values[m] = total[0];
  }
}

}  // namespace kasm
