#include "fit.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "linalg.hpp"

namespace kasm {
namespace {

struct LinAlgError : std::runtime_error {
  using std::runtime_error::runtime_error;
};
struct SolverError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

inline std::size_t at(int i, int j, int n) { return static_cast<std::size_t>(i) * n + j; }

// One model's moments for a job: totals, or totals minus one block. The
// annotation-weighted pair traces are stored annotation-major, (A, K, K), so
// every contraction below streams contiguous rows.
struct Moments {
  std::vector<double> pt0, pt1, tr0, tr1, qf0, qf1;
};

void job_moments(const ModelInput& m, int block, Moments& out) {
  const std::size_t K = m.K, A = m.A;
  auto take = [block](const double* total, const double* blocks, std::size_t size,
                      std::vector<double>& dst) {
    dst.assign(total, total + size);
    if (block >= 0) {
      const double* b = blocks + static_cast<std::size_t>(block) * size;
      for (std::size_t i = 0; i < size; ++i) dst[i] = total[i] - b[i];
    }
  };
  take(m.pt0, m.bpt0, K * K, out.pt0);
  take(m.tr0, m.btr0, K, out.tr0);
  take(m.tr1, m.btr1, K * A, out.tr1);
  take(m.qf0, m.bqf0, K, out.qf0);
  take(m.qf1, m.bqf1, K * A, out.qf1);
  out.pt1.resize(K * K * A);
  const double* b = block >= 0 ? m.bpt1 + static_cast<std::size_t>(block) * K * K * A : nullptr;
  for (std::size_t ij = 0; ij < K * K; ++ij)
    for (std::size_t a = 0; a < A; ++a)
      out.pt1[a * K * K + ij] = b ? m.pt1[ij * A + a] - b[ij * A + a] : m.pt1[ij * A + a];
}

// grouped_scaled_totals: kernel moments contracted with the gene coefficients.
void scaled_totals(const ModelInput& m, const Moments& t, const double* eta,
                   std::vector<double>& pair, std::vector<double>& trace,
                   std::vector<double>& quad, std::vector<double>& scale_work) {
  const int K = m.K, A = m.A, G = m.G;
  const std::size_t KK = static_cast<std::size_t>(K) * K;
  pair.assign(KK, 0.0);
  trace.assign(K, 0.0);
  quad.assign(K, 0.0);
  // scales[a][i] = eta[a, group(i)] on heritable kernels and zero elsewhere.
  scale_work.assign(static_cast<std::size_t>(A) * K, 0.0);
  for (int i : m.heritable)
    for (int a = 0; a < A; ++a) scale_work[at(a, i, K)] = eta[at(a, m.kernel_group[i], G)];
  for (int a = 0; a < A; ++a) {
    const double* d = &scale_work[at(a, 0, K)];
    const double* p = &t.pt1[a * KK];
    for (int i : m.heritable) {
      const double di = d[i];
      const double* pi = p + static_cast<std::size_t>(i) * K;
      double* out = &pair[static_cast<std::size_t>(i) * K];
      for (int j = 0; j < K; ++j) out[j] += di * d[j] * pi[j];
    }
  }
  for (int i : m.heritable) {
    double tr = 0.0, qf = 0.0;
    for (int a = 0; a < A; ++a) {
      const double si = scale_work[at(a, i, K)];
      tr += t.tr1[at(i, a, A)] * si;
      qf += t.qf1[at(i, a, A)] * si;
    }
    trace[i] = tr;
    quad[i] = qf;
  }
  for (int i : m.overdispersion) {
    for (int j : m.overdispersion) pair[at(i, j, K)] = t.pt0[at(i, j, K)];
    trace[i] = t.tr0[i];
    quad[i] = t.qf0[i];
  }
  if (!m.heritable.empty() && !m.overdispersion.empty()) {
    for (int i : m.heritable) {
      for (int j : m.overdispersion) {
        double s = 0.0;
        for (int a = 0; a < A; ++a) s += scale_work[at(a, i, K)] * t.pt1[a * KK + at(i, j, K)];
        pair[at(i, j, K)] = s;
        pair[at(j, i, K)] = s;
      }
    }
  }
}

struct Workspace {
  std::vector<double> pair, trace, quad, left, right, system, sub_right, chol, scale_work,
      gene_work, scale, normalized, solution;
  std::vector<int> live;
};

// _gram_solve on the live parameters. Returns false when rank deficient.
bool gram_solve(const std::vector<double>& system, const std::vector<double>& right, int n,
                std::vector<double>& solution, int& rank, Workspace& w,
                std::vector<double>& near_singular) {
  std::vector<double>& scale = w.scale;
  scale.resize(n);
  for (int i = 0; i < n; ++i) scale[i] = std::sqrt(system[at(i, i, n)]);
  // The normalized system, and its 1-norm: being symmetric, its largest row
  // sum. It is factored in place, and rebuilt for the exact path.
  auto normalize = [&](std::vector<double>& out) {
    out.resize(static_cast<std::size_t>(n) * n);
    double norm1 = 0.0;
    for (int i = 0; i < n; ++i) {
      const double si = scale[i];
      const double* src = system.data() + static_cast<std::size_t>(i) * n;
      double* dst = out.data() + static_cast<std::size_t>(i) * n;
      double sum = 0.0;
      for (int j = 0; j < n; ++j) {
        dst[j] = src[j] / (si * scale[j]);
        sum += std::abs(dst[j]);
      }
      norm1 = std::max(norm1, sum);
    }
    return norm1;
  };
  solution.resize(n);
  for (int i = 0; i < n; ++i) solution[i] = right[i] / scale[i];

  // Fast path: a successful Cholesky whose estimated condition number is far
  // below both the warning level (1e10) and numerical rank deficiency
  // (about 1 / (n eps)) proves full rank without an SVD.
  const double norm1 = normalize(w.chol);
  bool factored = cholesky(w.chol.data(), n);
  bool exact = !factored;
  if (factored) exact = !(cholesky_rcond(w.chol.data(), n, norm1) > 1e-7);
  std::vector<double>& normalized = w.normalized;
  if (exact) normalize(normalized);
  if (exact) {
    // numpy.linalg.matrix_rank and cond, from the singular values.
    const std::vector<double> values = singular_values(normalized.data(), n, n);
    const double largest = values.front(), smallest = values.back();
    const double tol = largest * n * kEps;
    rank = 0;
    for (double v : values) rank += v > tol;
    if (rank < n) {
      std::fill(solution.begin(), solution.end(), 0.0);
      return false;
    }
    const double condition = smallest > 0.0 ? largest / smallest : std::numeric_limits<double>::infinity();
    if (condition > 1e10) near_singular.push_back(condition);
  }
  rank = n;
  if (factored) {
    cholesky_solve(w.chol.data(), n, solution.data());
  } else if (!lu_solve(normalized, n, solution.data())) {
    throw LinAlgError("Singular matrix");
  }
  for (int i = 0; i < n; ++i) solution[i] /= scale[i];
  return true;
}

// solve_theta: the pooled kernel-coefficient system for fixed gene coefficients.
void solve_theta(const std::vector<ModelInput>& models, const std::vector<Moments>& moments,
                 int P, const std::vector<std::vector<double>>& values, std::vector<double>& theta,
                 std::vector<std::vector<double>>& traces, Workspace& w,
                 std::vector<double>& near_singular) {
  w.left.assign(static_cast<std::size_t>(P) * P, 0.0);
  w.right.assign(P, 0.0);
  traces.resize(models.size());
  for (std::size_t mi = 0; mi < models.size(); ++mi) {
    const ModelInput& m = models[mi];
    scaled_totals(m, moments[mi], values[mi].data(), w.pair, w.trace, w.quad, w.scale_work);
    for (int i = 0; i < m.K; ++i) {
      double* dst = w.left.data() + static_cast<std::size_t>(m.loc[i]) * P;
      const double* src = w.pair.data() + static_cast<std::size_t>(i) * m.K;
      for (int j = 0; j < m.K; ++j) dst[m.loc[j]] += m.weight * src[j];
    }
    for (int i = 0; i < m.K; ++i)
      w.right[m.loc[i]] += m.weight * (w.quad[i] - w.trace[i] / m.sample_size);
    traces[mi] = w.trace;
  }
  for (double v : w.left)
    if (!std::isfinite(v)) throw SolverError("pooled kernel system is non-finite");
  for (double v : w.right)
    if (!std::isfinite(v)) throw SolverError("pooled kernel system is non-finite");
  std::vector<int>& live = w.live;
  live.clear();
  for (int i = 0; i < P; ++i) {
    const double d = w.left[at(i, i, P)];
    if (d < 0) throw LinAlgError("pooled kernel system has negative curvature");
    if (d > 0) live.push_back(i);
  }
  if (live.empty()) throw LinAlgError("the pooled moment system has no live parameters");
  const int n = static_cast<int>(live.size());
  w.system.resize(static_cast<std::size_t>(n) * n);
  w.sub_right.resize(n);
  for (int a = 0; a < n; ++a) {
    for (int b = 0; b < n; ++b) w.system[at(a, b, n)] = w.left[at(live[a], live[b], P)];
    w.sub_right[a] = w.right[live[a]];
  }
  std::vector<double>& solution = w.solution;
  int rank = 0;
  bool ok_solve = gram_solve(w.system, w.sub_right, n, solution, rank, w, near_singular);
  if (!ok_solve) {
    char buffer[160];
    std::snprintf(buffer, sizeof buffer,
                  "the pooled moment system is rank deficient (%d live parameters, rank %d)", n,
                  rank);
    throw LinAlgError(buffer);
  }
  theta.assign(P, 0.0);
  for (int a = 0; a < n; ++a) theta[live[a]] = solution[a];
}

// _active_set_qp: primal active-set method for a small convex QP.
std::vector<double> active_set_qp(const std::vector<double>& Q, const std::vector<double>& c,
                                  const std::vector<double>& E, const std::vector<double>& b,
                                  const std::vector<int>& nonnegative, std::vector<double> x) {
  const int n = static_cast<int>(c.size());
  const int me = static_cast<int>(b.size());
  std::vector<char> bounded(n, 0), active(n, 0);
  for (int i : nonnegative) bounded[i] = 1;
  for (int i = 0; i < n; ++i) {
    active[i] = bounded[i] && x[i] <= 0;
    if (active[i]) x[i] = 0.0;
  }
  double scale = 1.0;
  for (double v : Q) scale = std::max(scale, std::abs(v));
  for (double v : c) scale = std::max(scale, std::abs(v));
  std::vector<double> gradient(n), step(n);
  for (int iteration = 0; iteration < 20 * n + 50; ++iteration) {
    std::vector<int> free;
    for (int i = 0; i < n; ++i)
      if (!active[i]) free.push_back(i);
    for (int i = 0; i < n; ++i) {
      double s = c[i];
      for (int j = 0; j < n; ++j) s += Q[at(i, j, n)] * x[j];
      gradient[i] = s;
    }
    const int k = static_cast<int>(free.size());
    const int size = k + me;
    std::vector<double> kkt(static_cast<std::size_t>(size) * size, 0.0), rhs(size, 0.0);
    for (int a = 0; a < k; ++a) {
      for (int bb = 0; bb < k; ++bb) kkt[at(a, bb, size)] = Q[at(free[a], free[bb], n)];
      for (int e = 0; e < me; ++e) {
        kkt[at(a, k + e, size)] = E[at(e, free[a], n)];
        kkt[at(k + e, a, size)] = E[at(e, free[a], n)];
      }
      rhs[a] = -gradient[free[a]];
    }
    std::vector<double> solution = rhs;
    if (!lu_solve(kkt, size, solution.data())) solution = lstsq(kkt.data(), size, size, rhs.data());
    double xmax = 0.0;
    for (double v : x) xmax = std::max(xmax, std::abs(v));
    const double tiny = 1e-12 * (1 + xmax);
    std::fill(step.begin(), step.end(), 0.0);
    for (int a = 0; a < k; ++a) step[free[a]] = solution[a];
    std::vector<double> nu(solution.begin() + k, solution.end());
    bool has_nu = true;
    double residual = 0.0;
    for (int r = 0; r < size; ++r) {
      double s = -rhs[r];
      for (int col = 0; col < size; ++col) s += kkt[at(r, col, size)] * solution[col];
      residual = std::max(residual, std::abs(s));
    }
    if (residual > 1e-10 * scale) {
      // Zero curvature with descent: project the gradient on the null space.
      const int rows = k + me;
      std::vector<double> stacked(static_cast<std::size_t>(rows) * k);
      for (int a = 0; a < k; ++a)
        for (int bb = 0; bb < k; ++bb) stacked[at(a, bb, k)] = Q[at(free[a], free[bb], n)];
      for (int e = 0; e < me; ++e)
        for (int bb = 0; bb < k; ++bb) stacked[at(k + e, bb, k)] = E[at(e, free[bb], n)];
      std::vector<double> s, v;
      svd(stacked.data(), rows, k, s, v);
      const double tol = (s.empty() ? 0.0 : s[0]) * kEps * std::max(rows, k);
      std::vector<double> descent(k, 0.0);
      for (int col = 0; col < k; ++col) {
        if (s[col] > tol) continue;
        double projection = 0.0;
        for (int a = 0; a < k; ++a) projection += v[at(a, col, k)] * gradient[free[a]];
        for (int a = 0; a < k; ++a) descent[a] -= v[at(a, col, k)] * projection;
      }
      double largest = 0.0;
      for (double d : descent) largest = std::max(largest, std::abs(d));
      if (largest > tiny) {
        for (int a = 0; a < k; ++a) step[free[a]] = descent[a];
        has_nu = false;
      }
    }
    double step_max = 0.0;
    for (double d : step) step_max = std::max(step_max, std::abs(d));
    if (has_nu && step_max <= tiny) {
      int best = -1;
      double best_value = 0.0;
      for (int i = 0; i < n; ++i) {
        if (!active[i]) continue;
        double multiplier = gradient[i];
        for (int e = 0; e < me; ++e) multiplier += E[at(e, i, n)] * nu[e];
        if (best < 0 || multiplier < best_value) {
          best = i;
          best_value = multiplier;
        }
      }
      if (best < 0 || best_value >= -1e-10 * scale) return x;
      active[best] = 0;
      continue;
    }
    int hit = -1;
    double ratio_min = std::numeric_limits<double>::infinity();
    bool any_blocking = false;
    for (int i = 0; i < n; ++i) {
      if (bounded[i] && !active[i] && step[i] < 0) {
        any_blocking = true;
        const double ratio = -x[i] / step[i];
        if (ratio < ratio_min) {
          ratio_min = ratio;
          hit = i;
        }
      }
    }
    if (!has_nu && !any_blocking) throw SolverError("active-set QP is unbounded");
    double alpha = has_nu ? 1.0 : std::numeric_limits<double>::infinity();
    if (any_blocking && ratio_min < alpha) {
      alpha = ratio_min;
      for (int i = 0; i < n; ++i) x[i] = x[i] + alpha * step[i];
      x[hit] = 0.0;
      active[hit] = 1;
    } else {
      for (int i = 0; i < n; ++i) x[i] = x[i] + alpha * step[i];
    }
  }
  throw SolverError("active-set QP did not converge");
}

// _constrained_grouped_simplex_solve.
std::vector<double> simplex_solve(std::vector<double> pair, std::vector<double> right,
                                  const std::vector<std::vector<int>>& groups) {
  const int n = static_cast<int>(right.size());
  for (double v : pair)
    if (!std::isfinite(v)) throw SolverError("constrained gene-coefficient system is non-finite");
  for (double v : right)
    if (!std::isfinite(v)) throw SolverError("constrained gene-coefficient system is non-finite");
  for (int i = 0; i < n; ++i)
    if (pair[at(i, i, n)] < 0)
      throw SolverError("constrained gene-coefficient system has negative curvature");
  for (const auto& group : groups) {
    bool support = false;
    for (int i : group) support |= pair[at(i, i, n)] > 0;
    if (!support) throw SolverError("constrained gene-coefficient group has no annotation support");
  }
  double strength = -std::numeric_limits<double>::infinity();
  for (const auto& group : groups)
    for (int i : group) strength = std::max(strength, pair[at(i, i, n)]);
  for (double& v : pair) v /= strength;
  for (double& v : right) v /= strength;
  std::vector<int> live, position(n, -1);
  for (int i = 0; i < n; ++i)
    if (pair[at(i, i, n)] > 0) {
      position[i] = static_cast<int>(live.size());
      live.push_back(i);
    }
  const int L = static_cast<int>(live.size());
  std::vector<double> scale(L);
  for (int a = 0; a < L; ++a) scale[a] = std::sqrt(pair[at(live[a], live[a], n)]);
  const int me = static_cast<int>(groups.size());
  std::vector<double> equality(static_cast<std::size_t>(me) * L, 0.0), start(L, 0.0), rhs(me);
  std::vector<int> nonnegative;
  for (int row = 0; row < me; ++row) {
    const auto& group = groups[row];
    int count = 0;
    for (int i : group) count += position[i] >= 0;
    for (int i : group) {
      const int p = position[i];
      if (p < 0) continue;
      equality[at(row, p, L)] = 1.0 / scale[p];
      start[p] = scale[p] * static_cast<double>(group.size()) / count;
    }
    rhs[row] = static_cast<double>(group.size());
  }
  for (const auto& group : groups)
    for (int i : group)
      if (position[i] >= 0) nonnegative.push_back(position[i]);
  std::vector<double> normalized(static_cast<std::size_t>(L) * L), linear(L);
  for (int a = 0; a < L; ++a) {
    for (int bb = 0; bb < L; ++bb)
      normalized[at(a, bb, L)] = pair[at(live[a], live[bb], n)] / (scale[a] * scale[bb]);
    linear[a] = -right[live[a]] / scale[a];
  }
  std::vector<double> coefficients =
      active_set_qp(normalized, linear, equality, rhs, nonnegative, start);
  std::vector<double> solution(n, 0.0);
  for (int a = 0; a < L; ++a) solution[live[a]] = coefficients[a] / scale[a];
  for (double v : solution)
    if (!std::isfinite(v))
      throw SolverError("constrained gene-coefficient solve returned non-finite values");
  for (const auto& group : groups) {
    double minimum = std::numeric_limits<double>::infinity();
    for (int i : group) minimum = std::min(minimum, solution[i]);
    if (minimum < -1e-10) throw SolverError("constrained gene-coefficient solve violated nonnegativity");
    double total = 0.0;
    for (int i : group) {
      solution[i] = std::max(solution[i], 0.0);
      total += solution[i];
    }
    const double factor = static_cast<double>(group.size()) / total;
    for (int i : group) solution[i] *= factor;
  }
  return solution;
}

// gene_coef_system followed by the constrained solve; returns eta (A, G).
std::vector<double> solve_gene(const ModelInput& m, const Moments& t, const double* theta_global) {
  const int K = m.K, A = m.A, G = m.G;
  const int no = static_cast<int>(m.od_params.size());
  const int AG = A * G;
  const int size = AG + no;
  std::vector<double> left(static_cast<std::size_t>(size) * size, 0.0), trace(size, 0.0),
      quad(size, 0.0);
  const auto& H = m.heritable;
  std::vector<double> local(K);
  for (int i = 0; i < K; ++i) local[i] = theta_global[m.loc[i]];
  for (int i : H) {
    const int g = m.kernel_group[i];
    for (int a = 0; a < A; ++a) {
      trace[g * A + a] += local[i] * t.tr1[at(i, a, A)];
      quad[g * A + a] += local[i] * t.qf1[at(i, a, A)];
    }
  }
  // left[gA + a, hA + a] = sum over i in g, j in h of theta_i theta_j pt1[a, i, j].
  std::vector<double> weighted(static_cast<std::size_t>(G) * K, 0.0);
  for (int j : H) weighted[at(m.kernel_group[j], j, K)] = local[j];
  const std::size_t KK = static_cast<std::size_t>(K) * K;
  for (int a = 0; a < A; ++a) {
    const double* p = &t.pt1[a * KK];
    for (int i : H) {
      const int g = m.kernel_group[i];
      const double* pi = p + static_cast<std::size_t>(i) * K;
      for (int h = 0; h < G; ++h) {
        const double* wh = &weighted[at(h, 0, K)];
        double s = 0.0;
#pragma omp simd reduction(+ : s)
        for (int j = 0; j < K; ++j) s += pi[j] * wh[j];
        left[at(g * A + a, h * A + a, size)] += local[i] * s;
      }
    }
  }
  auto od_position = [&](int kernel) {
    const int value = m.loc[kernel];
    return static_cast<int>(std::lower_bound(m.od_params.begin(), m.od_params.end(), value) -
                            m.od_params.begin());
  };
  for (int i : m.overdispersion) {
    const int p = AG + od_position(i);
    trace[p] += t.tr0[i];
    quad[p] += t.qf0[i];
    for (int j : m.overdispersion) left[at(p, AG + od_position(j), size)] += t.pt0[at(i, j, K)];
    for (int j : H) {
      const int base = m.kernel_group[j] * A;
      for (int a = 0; a < A; ++a) {
        const double cross = local[j] * t.pt1[a * KK + at(j, i, K)];
        left[at(base + a, p, size)] += cross;
        left[at(p, base + a, size)] += cross;
      }
    }
  }
  std::vector<double> right(size);
  for (int i = 0; i < size; ++i) right[i] = quad[i] - trace[i] / m.sample_size;
  std::vector<std::vector<int>> groups(G);
  for (int g = 0; g < G; ++g)
    for (int a = 0; a < A; ++a) groups[g].push_back(g * A + a);
  std::vector<double> solved = simplex_solve(std::move(left), std::move(right), groups);
  std::vector<double> eta(static_cast<std::size_t>(A) * G);
  for (int g = 0; g < G; ++g)
    for (int a = 0; a < A; ++a) eta[at(a, g, G)] = solved[g * A + a];
  return eta;
}

double moment_objective(const std::vector<ModelInput>& models, const std::vector<Moments>& moments,
                        const std::vector<std::vector<double>>& values,
                        const std::vector<std::vector<double>>& thetas, Workspace& w) {
  double total = 0.0;
  for (std::size_t mi = 0; mi < models.size(); ++mi) {
    const ModelInput& m = models[mi];
    scaled_totals(m, moments[mi], values[mi].data(), w.pair, w.trace, w.quad, w.scale_work);
    const auto& theta = thetas[mi];
    double quadratic = 0.0, linear = 0.0;
    std::vector<double> product(m.K, 0.0);
    for (int i = 0; i < m.K; ++i) {
      double s = 0.0;
      for (int j = 0; j < m.K; ++j) s += w.pair[at(i, j, m.K)] * theta[j];
      product[i] = s;
    }
    for (int i = 0; i < m.K; ++i) {
      quadratic += theta[i] * product[i];
      linear += (w.quad[i] - w.trace[i] / m.sample_size) * theta[i];
    }
    total += m.weight * (0.5 * quadratic - linear);
  }
  return total;
}

}  // namespace

bool gram_solve_step(const std::vector<double>& system, const std::vector<double>& right, int n,
                     std::vector<double>& solution, int& rank,
                     std::vector<double>& near_singular) {
  Workspace w;
  return gram_solve(system, right, n, solution, rank, w, near_singular);
}

std::vector<double> simplex_solve_step(std::vector<double> pair, std::vector<double> right,
                                       const std::vector<std::vector<int>>& groups) {
  return simplex_solve(std::move(pair), std::move(right), groups);
}

JobResult run_job(const std::vector<ModelInput>& models, int n_parameters, int block,
                  const double* start, const FitOptions& options) {
  JobResult result;
  try {
    std::vector<Moments> moments(models.size());
    std::vector<std::vector<double>> values(models.size());
    std::size_t offset = 0;
    for (std::size_t mi = 0; mi < models.size(); ++mi) {
      const ModelInput& m = models[mi];
      job_moments(m, block, moments[mi]);
      const std::size_t size = static_cast<std::size_t>(m.A) * m.G;
      values[mi].assign(start + offset, start + offset + size);
      offset += size;
      if (!options.fix_gene_coef) {
        for (int g = 0; g < m.G; ++g) {
          double mean = 0.0;
          for (int a = 0; a < m.A; ++a) mean += values[mi][at(a, g, m.G)];
          mean /= m.A;
          if (std::abs(mean) <= kEps) throw LinAlgError("grouped gene coefficient has zero scale");
          for (int a = 0; a < m.A; ++a) values[mi][at(a, g, m.G)] /= mean;
        }
      }
    }
    Workspace w;
    std::vector<double> theta;
    std::vector<std::vector<double>> traces;
    bool converged = false;
    double shift = std::numeric_limits<double>::infinity();
    int iteration = 0;
    if (options.fix_gene_coef) {
      converged = true;
      shift = 0.0;
    } else {
      for (iteration = 1; iteration <= options.max_iter; ++iteration) {
        solve_theta(models, moments, n_parameters, values, theta, traces, w, result.near_singular);
        std::vector<std::vector<double>> updated(models.size());
        for (std::size_t mi = 0; mi < models.size(); ++mi)
          updated[mi] = models[mi].A > 1 ? solve_gene(models[mi], moments[mi], theta.data())
                                         : values[mi];
        shift = -std::numeric_limits<double>::infinity();
        for (std::size_t mi = 0; mi < models.size(); ++mi) {
          double largest = -std::numeric_limits<double>::infinity();
          for (std::size_t i = 0; i < updated[mi].size(); ++i)
            largest = std::max(largest, std::abs(updated[mi][i] - values[mi][i]));
          shift = std::max(shift, largest);
        }
        values = std::move(updated);
        if (shift < options.tol) {
          converged = true;
          break;
        }
      }
      if (iteration > options.max_iter) iteration = options.max_iter;
    }
    solve_theta(models, moments, n_parameters, values, theta, traces, w, result.near_singular);
    std::vector<std::vector<double>> locals(models.size());
    for (std::size_t mi = 0; mi < models.size(); ++mi) {
      const ModelInput& m = models[mi];
      auto& local = locals[mi];
      local.resize(m.K);
      double residual = 1.0, dot = 0.0;
      for (int i = 0; i < m.K; ++i) {
        local[i] = theta[m.loc[i]];
        if (!std::isfinite(local[i]) || !std::isfinite(local[i] * traces[mi][i]))
          throw SolverError("random fit returned non-finite parameters or variance");
        dot += traces[mi][i] * local[i];
      }
      for (double v : values[mi])
        if (!std::isfinite(v)) throw SolverError("random fit returned non-finite parameters or variance");
      residual -= dot;
      result.theta.insert(result.theta.end(), local.begin(), local.end());
      result.gene_coef.insert(result.gene_coef.end(), values[mi].begin(), values[mi].end());
      result.trace.insert(result.trace.end(), traces[mi].begin(), traces[mi].end());
      result.residual.push_back(residual);
    }
    result.n_iter = iteration;
    result.converged = converged;
    result.shift = shift;
    result.objective = moment_objective(models, moments, values, locals, w);
  } catch (const LinAlgError& error) {
    result.status = kLinAlgError;
    result.message = error.what();
  } catch (const SolverError& error) {
    result.status = kRuntimeError;
    result.message = error.what();
  } catch (const std::runtime_error& error) {
    // Eigenvalue non-convergence, as numpy's "SVD did not converge".
    result.status = kLinAlgError;
    result.message = error.what();
  }
  return result;
}

void run_jobs(const std::vector<ModelInput>& models, int n_parameters,
              const std::vector<int>& blocks, const double* starts, std::size_t start_stride,
              const FitOptions& options, std::vector<JobResult>& results) {
  results.clear();
  results.reserve(blocks.size());
  for (std::size_t job = 0; job < blocks.size(); ++job)
    results.push_back(
        run_job(models, n_parameters, blocks[job], starts + job * start_stride, options));
}

void block_sums(std::int64_t n_genes, std::int64_t width, const double* values,
                std::int64_t n_channels, const double* weight, const std::int64_t* block,
                const std::int32_t* column_class, std::int64_t n_classes,
                const std::uint8_t* keep, double* out) {
  for (std::int64_t g = 0; g < n_genes; ++g) {
    if (block[g] < 0) continue;
    const double* row = values + g * width;
    // Most genes keep every class and take the plain sum.
    const std::uint8_t* kept = column_class == nullptr ? nullptr : keep + g * n_classes;
    if (kept != nullptr && std::all_of(kept, kept + n_classes, [](std::uint8_t k) { return k; }))
      kept = nullptr;
    for (std::int64_t c = 0; c < n_channels; ++c) {
      const double w = weight[g * n_channels + c];
      if (w == 0.0) continue;
      double* sum = out + (block[g] * n_channels + c) * width;
      if (kept == nullptr) {
        for (std::int64_t j = 0; j < width; ++j) sum[j] += w * row[j];
      } else {
        for (std::int64_t j = 0; j < width; ++j)
          if (kept[column_class[j]]) sum[j] += w * row[j];
      }
    }
  }
}

}  // namespace kasm
