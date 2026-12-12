#include "linalg.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <string>

namespace kasm {

Lapack lapack{};

namespace {

// A row-major matrix is its transpose in LAPACK's column-major order, so
// routines on general matrices get a transposed copy; symmetric matrices pass
// as they are.
std::vector<double> column_major(const double* a, int m, int n) {
  std::vector<double> out(static_cast<std::size_t>(m) * n);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j)
      out[static_cast<std::size_t>(j) * m + i] = a[static_cast<std::size_t>(i) * n + j];
  return out;
}

void check(int info, const char* routine) {
  if (info < 0) throw std::invalid_argument(std::string(routine) + ": invalid argument");
}

}  // namespace

bool cholesky(double* a, int n) {
  // Symmetric, so LAPACK's upper triangle is this one's lower triangle.
  char uplo = 'U';
  int info = 0;
  lapack.dpotf2(&uplo, &n, a, &n, &info);
  check(info, "dpotf2");
  return info == 0;
}

void cholesky_solve(const double* factor, int n, double* b) {
  char uplo = 'U';
  int one = 1, info = 0;
  lapack.dpotrs(&uplo, &n, &one, const_cast<double*>(factor), &n, b, &n, &info);
  check(info, "dpotrs");
}

double cholesky_rcond(const double* factor, int n, double norm1) {
  char uplo = 'U';
  int info = 0;
  double rcond = 0.0;
  std::vector<double> work(3 * static_cast<std::size_t>(n));
  std::vector<int> iwork(n);
  lapack.dpocon(&uplo, &n, const_cast<double*>(factor), &n, &norm1, &rcond, work.data(),
                iwork.data(), &info);
  check(info, "dpocon");
  return rcond;
}

bool lu_solve(const std::vector<double>& a, int n, double* b) {
  std::vector<double> lu = column_major(a.data(), n, n);
  std::vector<int> pivots(n);
  int one = 1, info = 0;
  lapack.dgesv(&n, &one, lu.data(), &n, pivots.data(), b, &n, &info);
  check(info, "dgesv");
  return info == 0;
}

namespace {

// dgesdd with jobz 'N' (values only) or 'S' (thin vectors), sizing its
// workspace by query.
void gesdd(char jobz, std::vector<double>& a, int m, int n, std::vector<double>& s,
           std::vector<double>& u, std::vector<double>& vt) {
  const int k = std::min(m, n);
  s.assign(k, 0.0);
  int ldu = std::max(1, m), ldvt = std::max(1, k);
  if (jobz == 'S') {
    u.assign(static_cast<std::size_t>(m) * k, 0.0);
    vt.assign(static_cast<std::size_t>(k) * n, 0.0);
  } else {
    u.assign(1, 0.0);
    vt.assign(1, 0.0);
  }
  std::vector<int> iwork(8 * static_cast<std::size_t>(std::max(k, 1)));
  int lda = std::max(1, m), lwork = -1, info = 0;
  double size = 0.0;
  lapack.dgesdd(&jobz, &m, &n, a.data(), &lda, s.data(), u.data(), &ldu, vt.data(), &ldvt, &size,
                &lwork, iwork.data(), &info);
  check(info, "dgesdd");
  lwork = static_cast<int>(size);
  std::vector<double> work(std::max(lwork, 1));
  lapack.dgesdd(&jobz, &m, &n, a.data(), &lda, s.data(), u.data(), &ldu, vt.data(), &ldvt,
                work.data(), &lwork, iwork.data(), &info);
  check(info, "dgesdd");
  if (info > 0) throw std::runtime_error("SVD did not converge");
}

}  // namespace

std::vector<double> singular_values(const double* a, int m, int n) {
  std::vector<double> copy = column_major(a, m, n), s, u, vt;
  gesdd('N', copy, m, n, s, u, vt);
  return s;
}

void svd(const double* a, int m, int n, std::vector<double>& s, std::vector<double>& v) {
  // V' in column-major order is V in row-major order.
  std::vector<double> copy = column_major(a, m, n), u;
  gesdd('S', copy, m, n, s, u, v);
}

std::vector<double> lstsq(const double* a, int m, int n, const double* b) {
  std::vector<double> copy = column_major(a, m, n);
  int ldb = std::max({1, m, n});
  std::vector<double> x(ldb, 0.0);
  std::copy(b, b + m, x.begin());
  std::vector<double> s(std::max(1, std::min(m, n)));
  double rcond = kEps * std::max(m, n), size = 0.0;
  int one = 1, lda = std::max(1, m), rank = 0, lwork = -1, info = 0, iwork_size = 0;
  lapack.dgelsd(&m, &n, &one, copy.data(), &lda, x.data(), &ldb, s.data(),
                &rcond, &rank, &size, &lwork, &iwork_size, &info);
  check(info, "dgelsd");
  lwork = static_cast<int>(size);
  std::vector<double> work(std::max(lwork, 1));
  std::vector<int> iwork(std::max(iwork_size, 1));
  lapack.dgelsd(&m, &n, &one, copy.data(), &lda, x.data(), &ldb, s.data(),
                &rcond, &rank, work.data(), &lwork, iwork.data(), &info);
  check(info, "dgelsd");
  if (info > 0) throw std::runtime_error("SVD did not converge in linear least squares");
  x.resize(n);
  return x;
}

PinvQuadform rank_one_pinv_quadform(const double* d, const double* z, const double* c, int n,
                                    double rtol) {
  // R's eigenvalues are the negatives of those of diag(-d) + z z', the form
  // dlaed4 solves: an ascending diagonal plus a positive rank-one update.
  double rho = 0.0, largest = 0.0;
  for (int i = 0; i < n; ++i) {
    rho += z[i] * z[i];
    largest = std::max(largest, std::abs(d[i]));
  }
  const double tol = 8.0 * kEps * std::max(largest, rho), root_rho = std::sqrt(rho);
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [d](int a, int b) { return d[a] > d[b]; });
  std::vector<double> diag(n), zv(n), cv(n);
  for (int i = 0; i < n; ++i) {
    diag[i] = -d[order[i]];
    zv[i] = z[order[i]];
    cv[i] = c[order[i]];
  }
  // Deflate as dlaed2: an entry whose z is negligible keeps its eigenvalue,
  // and a rotation of two nearly equal entries moves all of their z onto the
  // later one, leaving the earlier one's eigenvalue. Both perturb R by at
  // most tol. The rest stay strictly ascending.
  std::vector<double> deflated, deflated_c;  // R's eigenvalues, and c on their eigenvectors
  std::vector<int> kept;
  int previous = -1;
  for (int j = 0; j < n; ++j) {
    if (root_rho * std::abs(zv[j]) <= tol) {
      deflated.push_back(-diag[j]);
      deflated_c.push_back(cv[j]);
      continue;
    }
    if (previous >= 0) {
      const double tau = std::hypot(zv[j], zv[previous]);
      const double cs = zv[j] / tau, sn = -zv[previous] / tau;
      if (std::abs((diag[j] - diag[previous]) * cs * sn) <= tol) {
        const double dp = diag[previous], dj = diag[j], cp = cv[previous], cj = cv[j];
        deflated.push_back(-(dp * cs * cs + dj * sn * sn));
        deflated_c.push_back(cs * cp + sn * cj);
        diag[j] = dp * sn * sn + dj * cs * cs;
        zv[j] = tau;
        cv[j] = cs * cj - sn * cp;
      } else {
        kept.push_back(previous);
      }
    }
    previous = j;
  }
  if (previous >= 0) kept.push_back(previous);

  int k = static_cast<int>(kept.size());
  std::vector<double> poles(k), unit(k), coords(k);
  double update = 0.0;
  for (int i : kept) update += zv[i] * zv[i];
  for (int i = 0; i < k; ++i) {
    poles[i] = diag[kept[i]];
    unit[i] = zv[kept[i]] / std::sqrt(update);
    coords[i] = cv[kept[i]];
  }
  // Root j of the secular equation and its delta, poles - root; for k = 2
  // dlaed4 gives the unit eigenvector in delta instead.
  std::vector<double> roots(k), delta(k), pair;
  auto solve = [&](int j) {
    int index = j + 1, info = 0;
    lapack.dlaed4(&k, &index, poles.data(), unit.data(), delta.data(), &update, &roots[j], &info);
    return info == 0;
  };
  // Gu-Eisenstat: the z for which the computed roots are exact, so that the
  // eigenvectors built from it are orthogonal (dlaed3).
  std::vector<double> w(k, 1.0);
  for (int j = 0; j < k; ++j) {
    if (!solve(j)) return {0.0, 0, PinvQuadform::kNoConvergence};
    if (k == 2) pair.insert(pair.end(), delta.begin(), delta.end());
    if (k < 3) continue;
    for (int i = 0; i < j; ++i) w[i] *= delta[i] / (poles[i] - poles[j]);
    w[j] *= delta[j];
    for (int i = j + 1; i < k; ++i) w[i] *= delta[i] / (poles[i] - poles[j]);
  }
  if (k >= 3)
    for (int i = 0; i < k; ++i) w[i] = std::copysign(std::sqrt(std::max(-w[i], 0.0)), unit[i]);

  double scale = 0.0;
  for (double value : deflated) scale = std::max(scale, std::abs(value));
  for (double root : roots) scale = std::max(scale, std::abs(root));
  const double cut = rtol * scale;
  for (double value : deflated)
    if (std::abs(value) > cut && value < 0) return {0.0, 0, PinvQuadform::kNegativeSupport};
  for (double root : roots)
    if (std::abs(root) > cut && root > 0) return {0.0, 0, PinvQuadform::kNegativeSupport};
  PinvQuadform out;
  for (std::size_t i = 0; i < deflated.size(); ++i)
    if (std::abs(deflated[i]) > cut) {
      out.value += deflated_c[i] * deflated_c[i] / deflated[i];
      ++out.rank;
    }
  for (int j = 0; j < k; ++j) {
    if (std::abs(roots[j]) <= cut) continue;
    double projection = 0.0, length = 1.0;
    if (k == 1) {
      projection = coords[0];
    } else if (k == 2) {
      projection = pair[2 * j] * coords[0] + pair[2 * j + 1] * coords[1];
    } else {
      // The delta of root j again, rather than keeping k^2 of them.
      if (!solve(j)) return {0.0, 0, PinvQuadform::kNoConvergence};
      length = 0.0;
      for (int i = 0; i < k; ++i) {
        const double entry = w[i] / delta[i];
        projection += entry * coords[i];
        length += entry * entry;
      }
    }
    out.value += projection * projection / length / -roots[j];
    ++out.rank;
  }
  out.value = std::max(out.value, 0.0);
  return out;
}

}  // namespace kasm
