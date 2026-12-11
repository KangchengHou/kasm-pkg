#include "linalg.hpp"

#include <algorithm>
#include <cstddef>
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

}  // namespace kasm
