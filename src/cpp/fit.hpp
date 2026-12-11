// Alternating method-of-moments fits for random effects.
//
// A line-by-line port of kasm.fitting._alternating_fit_once without PSD
// constraints. Each job is one start of the point fit or one delete-block
// replicate.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace kasm {

struct ModelInput {
  int K = 0;  // kernels
  int A = 0;  // gene annotations
  int G = 0;  // gene-coefficient groups, max(kernel_group) + 1
  int n_blocks = 0;
  // Totals and per-block moments; blocks have a leading n_blocks axis.
  const double *pt0 = nullptr, *pt1 = nullptr, *tr0 = nullptr, *tr1 = nullptr, *qf0 = nullptr,
               *qf1 = nullptr;
  const double *bpt0 = nullptr, *bpt1 = nullptr, *btr0 = nullptr, *btr1 = nullptr,
               *bqf0 = nullptr, *bqf1 = nullptr;
  std::vector<int> kernel_group, overdispersion, heritable, loc, od_params;
  double sample_size = 1.0;
  double weight = 1.0;
};

enum Status : int { kOk = 0, kLinAlgError = 1, kRuntimeError = 2 };

struct JobResult {
  int status = kOk;
  std::string message;
  std::vector<double> theta;      // concatenated local theta per model
  std::vector<double> gene_coef;  // concatenated (A, G) row-major per model
  std::vector<double> trace;      // concatenated per model
  std::vector<double> residual;   // per model
  int n_iter = 0;
  bool converged = false;
  double shift = 0.0;
  double objective = 0.0;
  std::vector<double> near_singular;  // condition numbers above 1e10
};

struct FitOptions {
  bool fix_gene_coef = false;
  int max_iter = 50;
  double tol = 1e-6;
};

// block < 0 selects the totals; otherwise totals minus that block.
JobResult run_job(const std::vector<ModelInput>& models, int n_parameters, int block,
                  const double* start, const FitOptions& options);

// The fits' two solver steps alone, so tests can hold them to the Python
// solver: kasm.fitting._gram_solve (false when rank deficient) and
// _constrained_grouped_simplex_solve. Failures throw std::runtime_error.
bool gram_solve_step(const std::vector<double>& system, const std::vector<double>& right, int n,
                     std::vector<double>& solution, int& rank,
                     std::vector<double>& near_singular);
std::vector<double> simplex_solve_step(std::vector<double> pair, std::vector<double> right,
                                       const std::vector<std::vector<int>>& groups);

void run_jobs(const std::vector<ModelInput>& models, int n_parameters,
              const std::vector<int>& blocks, const double* starts, std::size_t start_stride,
              const FitOptions& options, std::vector<JobResult>& results);

// Jackknife block sums of gene rows: out[b, c, j] (zeroed by the caller) adds
// weight[g, c] * values[g, j] over the genes g of block b, in gene order, for
// each nonzero weight. Genes of a negative block are left out; with
// column_class, so is each column whose class keep[g] does not keep.
void block_sums(std::int64_t n_genes, std::int64_t width, const double* values,
                std::int64_t n_channels, const double* weight, const std::int64_t* block,
                const std::int32_t* column_class, std::int64_t n_classes,
                const std::uint8_t* keep, double* out);

}  // namespace kasm
