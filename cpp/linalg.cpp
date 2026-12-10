#include "linalg.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace kasm {

KASM_HOT bool cholesky_upper(double* a, int n) {
  // Right-looking with 4-row panels; the trailing update fuses the panel's
  // four rank-one terms into one contiguous pass.
  constexpr int kPanel = 4;
  for (int k0 = 0; k0 < n; k0 += kPanel) {
    const int k1 = std::min(n, k0 + kPanel);
    for (int k = k0; k < k1; ++k) {
      double* ak = a + static_cast<std::size_t>(k) * n;
      double d = ak[k];
      if (!(d > 0.0)) return false;
      d = std::sqrt(d);
      ak[k] = d;
      const double inv = 1.0 / d;
      for (int j = k + 1; j < n; ++j) ak[j] *= inv;
      for (int i = k + 1; i < k1; ++i) {
        double* ai = a + static_cast<std::size_t>(i) * n;
        const double f = ak[i];
        for (int j = i; j < n; ++j) ai[j] -= f * ak[j];
      }
    }
    if (k1 - k0 == kPanel) {
      const double* u0 = a + static_cast<std::size_t>(k0) * n;
      const double* u1 = u0 + n;
      const double* u2 = u1 + n;
      const double* u3 = u2 + n;
      for (int i = k1; i < n; ++i) {
        double* ai = a + static_cast<std::size_t>(i) * n;
        const double f0 = u0[i], f1 = u1[i], f2 = u2[i], f3 = u3[i];
#pragma omp simd
        for (int j = i; j < n; ++j) ai[j] -= f0 * u0[j] + f1 * u1[j] + f2 * u2[j] + f3 * u3[j];
      }
    } else {
      for (int i = k1; i < n; ++i) {
        double* ai = a + static_cast<std::size_t>(i) * n;
        for (int k = k0; k < k1; ++k) {
          const double* ak = a + static_cast<std::size_t>(k) * n;
          const double f = ak[i];
          for (int j = i; j < n; ++j) ai[j] -= f * ak[j];
        }
      }
    }
  }
  return true;
}

KASM_HOT void cholesky_solve(const double* u, int n, double* b) {
  // U' y = b (forward), column-oriented so the inner loop is contiguous.
  for (int k = 0; k < n; ++k) {
    const double* uk = u + static_cast<std::size_t>(k) * n;
    b[k] /= uk[k];
    const double f = b[k];
    for (int j = k + 1; j < n; ++j) b[j] -= f * uk[j];
  }
  // U x = y (backward).
  for (int i = n - 1; i >= 0; --i) {
    const double* ui = u + static_cast<std::size_t>(i) * n;
    double s = 0.0;
#pragma omp simd reduction(+ : s)
    for (int j = i + 1; j < n; ++j) s += ui[j] * b[j];
    b[i] = (b[i] - s) / ui[i];
  }
}

double cholesky_inverse_norm1_estimate(const double* u, int n, std::vector<double>& work) {
  // LAPACK dlacn2 for a symmetric matrix, so A^{-T} = A^{-1}.
  work.assign(3 * static_cast<std::size_t>(n), 0.0);
  double* x = work.data();
  double* sign = x + n;
  double* z = sign + n;
  auto norm1 = [n](const double* v) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += std::abs(v[i]);
    return s;
  };
  auto argmax_abs = [n](const double* v) {
    int j = 0;
    for (int i = 1; i < n; ++i)
      if (std::abs(v[i]) > std::abs(v[j])) j = i;
    return j;
  };
  for (int i = 0; i < n; ++i) x[i] = 1.0 / n;
  cholesky_solve(u, n, x);
  double estimate = norm1(x);
  if (n > 1) {
    for (int i = 0; i < n; ++i) sign[i] = x[i] >= 0.0 ? 1.0 : -1.0;
    std::copy(sign, sign + n, z);
    cholesky_solve(u, n, z);
    int j = argmax_abs(z);
    for (int iteration = 2; iteration <= 5; ++iteration) {
      std::fill(x, x + n, 0.0);
      x[j] = 1.0;
      cholesky_solve(u, n, x);
      const double previous = estimate;
      estimate = norm1(x);
      bool same_sign = true;
      for (int i = 0; i < n; ++i)
        if ((x[i] >= 0.0 ? 1.0 : -1.0) != sign[i]) {
          same_sign = false;
          break;
        }
      if (same_sign || estimate <= previous) {
        estimate = std::max(estimate, previous);
        break;
      }
      for (int i = 0; i < n; ++i) sign[i] = x[i] >= 0.0 ? 1.0 : -1.0;
      std::copy(sign, sign + n, z);
      cholesky_solve(u, n, z);
      const int last = j;
      j = argmax_abs(z);
      if (std::abs(z[last]) == std::abs(z[j])) break;
    }
  }
  // Higham's alternating-sign safeguard vector.
  for (int i = 0; i < n; ++i)
    x[i] = (i % 2 == 0 ? 1.0 : -1.0) * (1.0 + (n > 1 ? static_cast<double>(i) / (n - 1) : 0.0));
  cholesky_solve(u, n, x);
  return std::max(estimate, 2.0 * norm1(x) / (3.0 * n));
}

bool lu_solve(std::vector<double> a, int n, double* b) {
  std::vector<int> piv(n);
  for (int k = 0; k < n; ++k) {
    int p = k;
    double best = std::abs(a[static_cast<std::size_t>(k) * n + k]);
    for (int i = k + 1; i < n; ++i) {
      const double v = std::abs(a[static_cast<std::size_t>(i) * n + k]);
      if (v > best) {
        best = v;
        p = i;
      }
    }
    if (best == 0.0) return false;
    if (p != k) {
      for (int j = 0; j < n; ++j)
        std::swap(a[static_cast<std::size_t>(k) * n + j], a[static_cast<std::size_t>(p) * n + j]);
      std::swap(b[k], b[p]);
    }
    const double pivot = a[static_cast<std::size_t>(k) * n + k];
    for (int i = k + 1; i < n; ++i) {
      double* ai = a.data() + static_cast<std::size_t>(i) * n;
      const double f = ai[k] / pivot;
      ai[k] = f;
      const double* ak = a.data() + static_cast<std::size_t>(k) * n;
      for (int j = k + 1; j < n; ++j) ai[j] -= f * ak[j];
      b[i] -= f * b[k];
    }
  }
  for (int i = n - 1; i >= 0; --i) {
    const double* ai = a.data() + static_cast<std::size_t>(i) * n;
    double s = b[i];
    for (int j = i + 1; j < n; ++j) s -= ai[j] * b[j];
    b[i] = s / ai[i];
  }
  return true;
}

void svd_jacobi(const double* a, int m, int n, std::vector<double>& s, std::vector<double>& v,
                std::vector<double>* u_out) {
  // Columns of W = A V are rotated until mutually orthogonal.
  std::vector<double> w(static_cast<std::size_t>(m) * n);
  std::copy(a, a + static_cast<std::size_t>(m) * n, w.begin());
  v.assign(static_cast<std::size_t>(n) * n, 0.0);
  for (int i = 0; i < n; ++i) v[static_cast<std::size_t>(i) * n + i] = 1.0;
  for (int sweep = 0; sweep < 100; ++sweep) {
    double off = 0.0;
    for (int p = 0; p < n - 1; ++p) {
      for (int q = p + 1; q < n; ++q) {
        double alpha = 0.0, beta = 0.0, gamma = 0.0;
        for (int i = 0; i < m; ++i) {
          const double wp = w[static_cast<std::size_t>(i) * n + p];
          const double wq = w[static_cast<std::size_t>(i) * n + q];
          alpha += wp * wp;
          beta += wq * wq;
          gamma += wp * wq;
        }
        if (gamma == 0.0) continue;
        const double scale = std::sqrt(alpha * beta);
        if (scale == 0.0 || std::abs(gamma) <= kEps * scale) continue;
        off = std::max(off, std::abs(gamma) / scale);
        const double zeta = (beta - alpha) / (2.0 * gamma);
        const double t = (zeta >= 0.0 ? 1.0 : -1.0) / (std::abs(zeta) + std::sqrt(1.0 + zeta * zeta));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double sn = c * t;
        for (int i = 0; i < m; ++i) {
          double& wp = w[static_cast<std::size_t>(i) * n + p];
          double& wq = w[static_cast<std::size_t>(i) * n + q];
          const double tp = wp;
          wp = c * tp - sn * wq;
          wq = sn * tp + c * wq;
        }
        for (int i = 0; i < n; ++i) {
          double& vp = v[static_cast<std::size_t>(i) * n + p];
          double& vq = v[static_cast<std::size_t>(i) * n + q];
          const double tp = vp;
          vp = c * tp - sn * vq;
          vq = sn * tp + c * vq;
        }
      }
    }
    if (off <= kEps) break;
  }
  s.assign(n, 0.0);
  for (int j = 0; j < n; ++j) {
    double norm = 0.0;
    for (int i = 0; i < m; ++i) norm += w[static_cast<std::size_t>(i) * n + j] * w[static_cast<std::size_t>(i) * n + j];
    s[j] = std::sqrt(norm);
  }
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return s[x] > s[y]; });
  std::vector<double> sorted_s(n), sorted_v(static_cast<std::size_t>(n) * n);
  for (int j = 0; j < n; ++j) {
    sorted_s[j] = s[order[j]];
    for (int i = 0; i < n; ++i)
      sorted_v[static_cast<std::size_t>(i) * n + j] = v[static_cast<std::size_t>(i) * n + order[j]];
  }
  if (u_out != nullptr) {
    u_out->assign(static_cast<std::size_t>(m) * n, 0.0);
    for (int j = 0; j < n; ++j) {
      const double sj = sorted_s[j];
      if (sj == 0.0) continue;
      for (int i = 0; i < m; ++i)
        (*u_out)[static_cast<std::size_t>(i) * n + j] = w[static_cast<std::size_t>(i) * n + order[j]] / sj;
    }
  }
  s.swap(sorted_s);
  v.swap(sorted_v);
}

KASM_HOT std::vector<double> symmetric_eigenvalues(const double* a, int n) {
  // Householder reduction to tridiagonal form, then implicit QL. Both are
  // backward stable, so eigenvalues carry absolute error O(eps ||A||) as in
  // LAPACK's dsyevd/dgesdd used by numpy.
  std::vector<double> m(a, a + static_cast<std::size_t>(n) * n);
  std::vector<double> d(n, 0.0), e(n, 0.0), v(n, 0.0), w(n, 0.0);
  for (int k = 0; k + 2 < n; ++k) {
    const double* row = m.data() + static_cast<std::size_t>(k) * n;
    double norm2 = 0.0;
    for (int i = k + 1; i < n; ++i) norm2 += row[i] * row[i];
    d[k] = row[k];
    if (norm2 == 0.0) continue;
    const double norm = std::sqrt(norm2);
    const double x0 = row[k + 1];
    const double alpha = x0 > 0.0 ? -norm : norm;
    const double inv = 1.0 / std::sqrt(2.0 * (norm2 + std::abs(x0) * norm));
    for (int i = k + 1; i < n; ++i) v[i] = row[i] * inv;
    v[k + 1] = (x0 - alpha) * inv;
    e[k] = alpha;
    double kappa = 0.0;
    for (int i = k + 1; i < n; ++i) {
      const double* mi = m.data() + static_cast<std::size_t>(i) * n;
      double s = 0.0;
#pragma omp simd reduction(+ : s)
      for (int j = k + 1; j < n; ++j) s += mi[j] * v[j];
      w[i] = s;
      kappa += v[i] * s;
    }
    for (int i = k + 1; i < n; ++i) w[i] -= kappa * v[i];
    for (int i = k + 1; i < n; ++i) {
      double* mi = m.data() + static_cast<std::size_t>(i) * n;
      const double vi = 2.0 * v[i], wi = 2.0 * w[i];
#pragma omp simd
      for (int j = k + 1; j < n; ++j) mi[j] -= vi * w[j] + wi * v[j];
    }
  }
  if (n >= 2) {
    d[n - 2] = m[static_cast<std::size_t>(n - 2) * n + n - 2];
    e[n - 2] = m[static_cast<std::size_t>(n - 1) * n + n - 2];
  }
  if (n >= 1) d[n - 1] = m[static_cast<std::size_t>(n) * n - 1];

  // Implicit QL with Wilkinson shifts; e[i] couples d[i] and d[i + 1].
  for (int l = 0; l < n; ++l) {
    int iteration = 0, last;
    do {
      for (last = l; last < n - 1; ++last) {
        const double dd = std::abs(d[last]) + std::abs(d[last + 1]);
        if (std::abs(e[last]) <= kEps * dd) break;
      }
      if (last == l) break;
      if (++iteration > 100) throw std::runtime_error("symmetric eigenvalues did not converge");
      double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
      double r = std::hypot(g, 1.0);
      g = d[last] - d[l] + e[l] / (g + std::copysign(r, g));
      double s = 1.0, c = 1.0, p = 0.0;
      int i = last - 1;
      bool deflated = false;
      for (; i >= l; --i) {
        const double f = s * e[i];
        const double b = c * e[i];
        r = std::hypot(f, g);
        e[i + 1] = r;
        if (r == 0.0) {
          d[i + 1] -= p;
          e[last] = 0.0;
          deflated = true;
          break;
        }
        s = f / r;
        c = g / r;
        g = d[i + 1] - p;
        r = (d[i] - g) * s + 2.0 * c * b;
        p = s * r;
        d[i + 1] = g + p;
        g = c * r - b;
      }
      if (deflated) continue;
      d[l] -= p;
      e[l] = g;
      e[last] = 0.0;
    } while (true);
  }
  return d;
}

std::vector<double> lstsq(const double* a, int m, int n, const double* b) {
  // Square or tall systems only arise here (KKT matrices).
  std::vector<double> s, v, u;
  svd_jacobi(a, m, n, s, v, &u);
  const double tol = (s.empty() ? 0.0 : s[0]) * kEps * std::max(m, n);
  std::vector<double> x(n, 0.0);
  for (int j = 0; j < n; ++j) {
    if (!(s[j] > tol)) continue;
    double coefficient = 0.0;
    for (int i = 0; i < m; ++i) coefficient += u[static_cast<std::size_t>(i) * n + j] * b[i];
    coefficient /= s[j];
    for (int i = 0; i < n; ++i) x[i] += v[static_cast<std::size_t>(i) * n + j] * coefficient;
  }
  return x;
}

}  // namespace kasm
