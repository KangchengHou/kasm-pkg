// Small dense linear algebra for the fitting core.
//
// Matrices are row-major and at most a few hundred rows, so these routines
// favour simplicity and exact LAPACK-like semantics over blocking.
#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

// Hot loops get an AVX2/FMA clone on x86-64 Linux, chosen at load time.
#if defined(__x86_64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
#define KASM_HOT __attribute__((target_clones("arch=x86-64-v3", "default")))
#else
#define KASM_HOT
#endif

namespace kasm {

constexpr double kEps = std::numeric_limits<double>::epsilon();

// In-place upper Cholesky A = U'U of a symmetric matrix stored row-major.
// Only the upper triangle is read and written. Returns false when a pivot is
// not positive.
bool cholesky_upper(double* a, int n);

// Solve U'U x = b in place with an upper Cholesky factor.
void cholesky_solve(const double* u, int n, double* b);

// Hager/Higham estimate of ||A^{-1}||_1 for an SPD matrix from its Cholesky
// factor (LAPACK dlacn2 iteration). A lower bound that is rarely far off.
double cholesky_inverse_norm1_estimate(const double* u, int n, std::vector<double>& work);

// LU with partial pivoting (LAPACK dgesv semantics). Returns false when a
// pivot is exactly zero, as numpy.linalg.solve raises.
bool lu_solve(std::vector<double> a, int n, double* b);

// Thin singular value decomposition A = U diag(s) V' of an m x n matrix with
// m >= n by one-sided Jacobi. s is sorted descending; v is n x n row-major
// with the right singular vectors as columns.
void svd_jacobi(const double* a, int m, int n, std::vector<double>& s, std::vector<double>& v,
                std::vector<double>* u = nullptr);

// Eigenvalues of a symmetric matrix (Householder tridiagonalization and QL).
std::vector<double> symmetric_eigenvalues(const double* a, int n);

// Minimum-norm least squares (numpy.linalg.lstsq with rcond=None).
std::vector<double> lstsq(const double* a, int m, int n, const double* b);

}  // namespace kasm
