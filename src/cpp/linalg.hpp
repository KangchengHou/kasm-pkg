// Small dense linear algebra for the compiled core, on SciPy's LAPACK.
//
// Matrices are row-major. The LAPACK routines are the ones SciPy exports in
// scipy.linalg.cython_lapack, bound when the module is imported, so the core
// links against no LAPACK of its own.
#pragma once

#include <limits>
#include <vector>

namespace kasm {

constexpr double kEps = std::numeric_limits<double>::epsilon();

// The routines, with the signatures scipy.linalg.cython_lapack exports.
struct Lapack {
  void (*dpotf2)(char*, int*, double*, int*, int*);
  void (*dpotrs)(char*, int*, int*, double*, int*, double*, int*, int*);
  void (*dpocon)(char*, int*, double*, int*, double*, double*, double*, int*, int*);
  void (*dgesv)(int*, int*, double*, int*, int*, double*, int*, int*);
  void (*dgesdd)(char*, int*, int*, double*, int*, double*, double*, int*, double*, int*,
                 double*, int*, int*, int*);
  void (*dgelsd)(int*, int*, int*, double*, int*, double*, int*, double*, double*, int*,
                 double*, int*, int*, int*);
  void (*dlaed4)(int*, int*, double*, double*, double*, double*, double*, int*);
};
extern Lapack lapack;

// In-place Cholesky factorization of a full symmetric matrix (dpotf2: these
// systems are too small to gain from dpotrf's blocking). The factor replaces
// one triangle. Returns false when A is not positive definite.
bool cholesky(double* a, int n);

// Solve A x = b in place with the factor from cholesky (dpotrs).
void cholesky_solve(const double* factor, int n, double* b);

// Reciprocal 1-norm condition estimate of A from its factor and 1-norm
// (dpocon).
double cholesky_rcond(const double* factor, int n, double norm1);

// Solve A x = b in place by LU with partial pivoting (dgesv, as
// numpy.linalg.solve). Returns false when a pivot is exactly zero.
bool lu_solve(const std::vector<double>& a, int n, double* b);

// Singular values of an m x n matrix, descending (dgesdd).
std::vector<double> singular_values(const double* a, int m, int n);

// Thin SVD of an m x n matrix with m >= n (dgesdd): s descending, and v the
// n x n right singular vectors as columns.
void svd(const double* a, int m, int n, std::vector<double>& s, std::vector<double>& v);

// Minimum-norm least squares (dgelsd, as numpy.linalg.lstsq with rcond=None).
std::vector<double> lstsq(const double* a, int m, int n, const double* b);

// c' R+ c and the rank of R+ for R = diag(d) - z z' of order n, where R+
// keeps the eigenvalues with |l| > rtol max|l|.
struct PinvQuadform {
  enum Status { kSolved = 0, kNegativeSupport, kNoConvergence };
  double value = 0.0;
  int rank = 0;
  Status status = kSolved;
};

// The pseudo-inverse quadratic form a dense eigendecomposition of R gives, in
// O(n^2) time and O(n) memory, by the merge step of LAPACK's divide and
// conquer eigensolver: dlaed2's deflation, dlaed4's secular equation roots and
// dlaed3's Gu-Eisenstat eigenvectors. The status flags a retained negative
// eigenvalue or a root dlaed4 could not find; the value and rank are then 0.
PinvQuadform rank_one_pinv_quadform(const double* d, const double* z, const double* c, int n,
                                    double rtol);

}  // namespace kasm
