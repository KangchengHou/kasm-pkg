// Python bindings for the compiled KASM core.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

#include "aligned.hpp"
#include "burden.hpp"
#include "covar.hpp"
#include "fit.hpp"
#include "linalg.hpp"
#include "panel.hpp"
#include "sweep.hpp"

namespace nb = nanobind;

using Doubles = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using Ints = nb::ndarray<const std::int64_t, nb::c_contig, nb::device::cpu>;
using OutDoubles = nb::ndarray<nb::numpy, double>;
using Int32s = nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu>;
using Bytes = nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu>;
using Writable = nb::ndarray<double, nb::c_contig, nb::device::cpu>;

namespace {

std::vector<int> to_ints(const Ints& values) {
  std::vector<int> out(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) out[i] = static_cast<int>(values.data()[i]);
  return out;
}

template <class T>
nb::ndarray<nb::numpy, T> owned_vector(std::vector<T> values) {
  auto* owned = new std::vector<T>(std::move(values));
  nb::capsule owner(owned, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
  const std::size_t shape[1] = {owned->size()};
  return nb::ndarray<nb::numpy, T>(owned->data(), 1, shape, owner);
}

OutDoubles to_array(std::vector<double> values, std::vector<std::size_t> shape) {
  auto* owned = new std::vector<double>(std::move(values));
  nb::capsule owner(owned, [](void* p) noexcept { delete static_cast<std::vector<double>*>(p); });
  return OutDoubles(owned->data(), shape.size(), shape.data(), owner);
}

// The caller's own array, without implicit conversion: callers keep raw
// pointers past the cast, which a converted copy would not outlive.
template <class Array>
Array exact(nb::handle value, const char* key) {
  Array array;
  if (!nb::try_cast<Array>(value, array, false))
    throw std::invalid_argument(std::string("array ") + key + " has the wrong dtype or layout");
  return array;
}

// The shape the fits read an array in, checked because they index it through
// raw pointers.
const double* shaped(const Doubles& array, const char* key, std::vector<std::size_t> shape) {
  bool ok = array.ndim() == shape.size();
  for (std::size_t i = 0; ok && i < shape.size(); ++i) ok = array.shape(i) == shape[i];
  if (!ok) throw std::invalid_argument(std::string("fit array ") + key + " has the wrong shape");
  return array.data();
}

// models: list of dicts with totals, blocks and index metadata.
nb::dict fit_jobs(nb::list models_in, int n_parameters, Ints blocks_in, Doubles starts,
                  bool fix_gene_coef, int max_iter, double tol) {
  std::vector<kasm::ModelInput> models;
  std::vector<nb::object> keep_alive;
  std::vector<int> blocks = to_ints(blocks_in);
  std::size_t n_start = 0;
  for (nb::handle item : models_in) {
    nb::dict d = nb::borrow<nb::dict>(item);
    kasm::ModelInput m;
    auto get = [&](const char* key) {
      Doubles array = exact<Doubles>(d[key], key);
      keep_alive.push_back(nb::borrow(d[key]));
      return array;
    };
    Doubles tr1 = get("tr1"), btr0 = get("btr0");
    if (tr1.ndim() != 2 || btr0.ndim() != 2)
      throw std::invalid_argument("fit arrays tr1 and btr0 must be matrices");
    const std::size_t K = tr1.shape(0), A = tr1.shape(1), n_blocks = btr0.shape(0);
    m.K = static_cast<int>(K);
    m.A = static_cast<int>(A);
    m.n_blocks = static_cast<int>(n_blocks);
    m.pt0 = shaped(get("pt0"), "pt0", {K, K});
    m.pt1 = shaped(get("pt1"), "pt1", {K, K, A});
    m.tr0 = shaped(get("tr0"), "tr0", {K});
    m.tr1 = tr1.data();
    m.qf0 = shaped(get("qf0"), "qf0", {K});
    m.qf1 = shaped(get("qf1"), "qf1", {K, A});
    m.bpt0 = shaped(get("bpt0"), "bpt0", {n_blocks, K, K});
    m.bpt1 = shaped(get("bpt1"), "bpt1", {n_blocks, K, K, A});
    m.btr0 = shaped(btr0, "btr0", {n_blocks, K});
    m.btr1 = shaped(get("btr1"), "btr1", {n_blocks, K, A});
    m.bqf0 = shaped(get("bqf0"), "bqf0", {n_blocks, K});
    m.bqf1 = shaped(get("bqf1"), "bqf1", {n_blocks, K, A});
    m.kernel_group = to_ints(nb::cast<Ints>(d["kernel_group"]));
    m.overdispersion = to_ints(nb::cast<Ints>(d["overdispersion"]));
    m.loc = to_ints(nb::cast<Ints>(d["kernel_coef_loc"]));
    m.sample_size = nb::cast<double>(d["sample_size"]);
    m.weight = nb::cast<double>(d["weight"]);
    if (K == 0 || A == 0 || m.kernel_group.size() != K || m.loc.size() != K)
      throw std::invalid_argument("kernel groups and locations must cover every kernel");
    std::vector<char> is_od(K, 0);
    for (int i : m.overdispersion) {
      if (i < 0 || static_cast<std::size_t>(i) >= K)
        throw std::invalid_argument("overdispersion kernel out of range");
      is_od[i] = 1;
    }
    for (std::size_t i = 0; i < K; ++i) {
      if (m.loc[i] < 0 || m.loc[i] >= n_parameters)
        throw std::invalid_argument("kernel coefficient location out of range");
      if (!is_od[i]) {
        if (m.kernel_group[i] < 0) throw std::invalid_argument("heritable kernel without a group");
        m.heritable.push_back(static_cast<int>(i));
      }
    }
    m.G = *std::max_element(m.kernel_group.begin(), m.kernel_group.end()) + 1;
    for (int block : blocks)
      if (block < -1 || block >= m.n_blocks) throw std::invalid_argument("fit block out of range");
    n_start += A * static_cast<std::size_t>(m.G);
    for (int i : m.overdispersion) m.od_params.push_back(m.loc[i]);
    std::sort(m.od_params.begin(), m.od_params.end());
    m.od_params.erase(std::unique(m.od_params.begin(), m.od_params.end()), m.od_params.end());
    models.push_back(std::move(m));
  }
  const std::size_t n_jobs = blocks.size();
  if (n_jobs > 0) shaped(starts, "starts", {n_jobs, n_start});
  const std::size_t stride = n_start;
  kasm::FitOptions options{fix_gene_coef, max_iter, tol};
  std::vector<kasm::JobResult> results;
  {
    nb::gil_scoped_release release;
    kasm::run_jobs(models, n_parameters, blocks, starts.data(), stride, options, results);
  }
  std::size_t n_theta = 0, n_eta = 0;
  for (const auto& m : models) {
    n_theta += m.K;
    n_eta += static_cast<std::size_t>(m.A) * m.G;
  }
  std::vector<double> theta(n_jobs * n_theta, 0.0), trace(n_jobs * n_theta, 0.0),
      eta(n_jobs * n_eta, 0.0), residual(n_jobs * models.size(), 0.0), shift(n_jobs),
      objective(n_jobs), n_iter(n_jobs), converged(n_jobs), status(n_jobs);
  nb::list messages, near_singular;
  for (std::size_t j = 0; j < n_jobs; ++j) {
    const auto& r = results[j];
    status[j] = r.status;
    messages.append(r.message);
    nb::list conditions;
    for (double c : r.near_singular) conditions.append(c);
    near_singular.append(conditions);
    if (r.status != kasm::kOk) continue;
    std::copy(r.theta.begin(), r.theta.end(), theta.begin() + j * n_theta);
    std::copy(r.trace.begin(), r.trace.end(), trace.begin() + j * n_theta);
    std::copy(r.gene_coef.begin(), r.gene_coef.end(), eta.begin() + j * n_eta);
    std::copy(r.residual.begin(), r.residual.end(), residual.begin() + j * models.size());
    shift[j] = r.shift;
    objective[j] = r.objective;
    n_iter[j] = r.n_iter;
    converged[j] = r.converged;
  }
  nb::dict out;
  out["status"] = to_array(std::move(status), {n_jobs});
  out["message"] = messages;
  out["near_singular"] = near_singular;
  out["theta"] = to_array(std::move(theta), {n_jobs, n_theta});
  out["trace"] = to_array(std::move(trace), {n_jobs, n_theta});
  out["gene_coef"] = to_array(std::move(eta), {n_jobs, n_eta});
  out["residual"] = to_array(std::move(residual), {n_jobs, models.size()});
  out["shift"] = to_array(std::move(shift), {n_jobs});
  out["objective"] = to_array(std::move(objective), {n_jobs});
  out["n_iter"] = to_array(std::move(n_iter), {n_jobs});
  out["converged"] = to_array(std::move(converged), {n_jobs});
  return out;
}

// Arrays are borrowed from the caller, which keeps them alive for the call.
// Every array's size is checked here, since the sweep writes through raw
// pointers, which outlive the cast (see exact).
template <class Array>
auto* sized(const nb::dict& d, const char* key, std::size_t expected, bool optional) {
  using Pointer = decltype(nb::cast<Array>(d[key]).data());
  if (!d.contains(key) || d[key].is_none()) {
    if (optional) return static_cast<Pointer>(nullptr);
    throw std::invalid_argument(std::string("missing sweep array ") + key);
  }
  Array array = exact<Array>(d[key], key);
  if (array.size() != expected)
    throw std::invalid_argument(std::string("sweep array ") + key + " has the wrong size");
  return array.data();
}

std::vector<int> int32_vector(const nb::dict& d, const char* key) {
  Int32s values = nb::cast<Int32s>(d[key]);
  return std::vector<int>(values.data(), values.data() + values.size());
}

void gene_sweep(nb::dict data_in, nb::list targets_in, bool trace_only) {
  kasm::SweepData data;
  Doubles design = nb::cast<Doubles>(data_in["design"]);
  Doubles diag = nb::cast<Doubles>(data_in["diag"]);
  Ints gene_offset = nb::cast<Ints>(data_in["gene_offset"]);
  if (gene_offset.size() < 1 || design.ndim() != 2 || diag.ndim() != 2)
    throw std::invalid_argument("invalid sweep design");
  const std::size_t genes = gene_offset.size() - 1;
  const std::size_t rows = static_cast<std::size_t>(gene_offset.data()[genes]);
  if (gene_offset.data()[0] != 0 || design.shape(1) != rows || diag.shape(1) != rows)
    throw std::invalid_argument("sweep arrays must cover every gene's variants");
  for (std::size_t g = 0; g < genes; ++g)
    if (gene_offset.data()[g + 1] < gene_offset.data()[g])
      throw std::invalid_argument("gene offsets must not decrease");
  data.n_genes = static_cast<int>(genes);
  data.n_rows = static_cast<std::int64_t>(rows);
  data.n_cols = static_cast<int>(design.shape(0));
  data.n_diag = static_cast<int>(diag.shape(0));
  data.gene_offset = gene_offset.data();
  data.design = design.data();
  data.diag = diag.data();
  data.located = sized<Int32s>(data_in, "located", rows, false);
  data.scale = sized<Doubles>(data_in, "scale", rows, false);
  data.beta = sized<Doubles>(data_in, "beta", rows, false);
  data.owner = sized<Int32s>(data_in, "owner", data.n_cols, false);
  data.partition = sized<Int32s>(data_in, "partition", rows, true);
  if (data_in.contains("annotation") && !data_in["annotation"].is_none()) {
    Doubles annotation = exact<Doubles>(data_in["annotation"], "annotation");
    if (annotation.ndim() != 2 || annotation.shape(1) != rows)
      throw std::invalid_argument("sweep annotations must cover every variant");
    data.annotation = annotation.data();
    data.n_annot = static_cast<int>(annotation.shape(0));
  }
  Ints row_offset = nb::cast<Ints>(data_in["row_offset"]);
  if (row_offset.size() < 1) throw std::invalid_argument("invalid panel block offsets");
  const std::size_t blocks = row_offset.size() - 1;
  data.block = sized<Int32s>(data_in, "block", genes, false);
  data.row_offset = row_offset.data();
  data.indptr_offset = sized<Ints>(data_in, "indptr_offset", blocks + 1, false);
  data.nnz_offset = sized<Ints>(data_in, "nnz_offset", blocks + 1, false);
  Int32s indptr = nb::cast<Int32s>(data_in["indptr"]);
  Int32s indices = nb::cast<Int32s>(data_in["indices"]);
  Doubles values = nb::cast<Doubles>(data_in["data"]);
  Doubles mean = nb::cast<Doubles>(data_in["mean"]);
  data.indptr = indptr.data();
  data.indices = indices.data();
  data.data = values.data();
  data.mean = mean.data();
  // The blocks genes read must lie inside the concatenated buffers, and every
  // variant's panel row inside its gene's block.
  for (std::size_t g = 0; g < genes; ++g) {
    const std::int32_t b = data.block[g];
    if (b < 0) {
      for (std::int64_t i = data.gene_offset[g]; i < data.gene_offset[g + 1]; ++i)
        if (data.located[i] >= 0) throw std::invalid_argument("panel row out of range");
      continue;
    }
    if (static_cast<std::size_t>(b) >= blocks) throw std::invalid_argument("invalid panel block");
    const std::int64_t r0 = data.row_offset[b], r1 = data.row_offset[b + 1];
    const std::int64_t p0 = data.indptr_offset[b], z0 = data.nnz_offset[b];
    if (r0 < 0 || r1 < r0 || r1 > static_cast<std::int64_t>(mean.size()) || p0 < 0 ||
        p0 + (r1 - r0) + 1 > static_cast<std::int64_t>(indptr.size()))
      throw std::invalid_argument("invalid panel block offsets");
    const std::int64_t n_panel = r1 - r0;
    const std::int32_t* ip = data.indptr + p0;
    if (ip[0] != 0 || z0 < 0 || z0 + ip[n_panel] > static_cast<std::int64_t>(values.size()) ||
        z0 + ip[n_panel] > static_cast<std::int64_t>(indices.size()))
      throw std::invalid_argument("invalid panel block entries");
    for (std::int64_t i = data.gene_offset[g]; i < data.gene_offset[g + 1]; ++i)
      if (data.located[i] >= n_panel) throw std::invalid_argument("panel row out of range");
  }
  data.total_het = sized<Writable>(data_in, "total_het", genes, true);
  data.r_diag = sized<Writable>(data_in, "r_diag", rows, true);

  std::vector<kasm::SweepTarget> targets;
  for (nb::handle item : targets_in) {
    nb::dict d = nb::borrow<nb::dict>(item);
    kasm::SweepTarget t;
    t.kernels.kind = int32_vector(d, "kind");
    t.kernels.p = int32_vector(d, "p");
    t.kernels.q = int32_vector(d, "q");
    Doubles c = nb::cast<Doubles>(d["c"]);
    t.kernels.c.assign(c.data(), c.data() + c.size());
    const int K = t.kernels.K = static_cast<int>(t.kernels.kind.size());
    if (t.kernels.p.size() != static_cast<std::size_t>(K) ||
        t.kernels.q.size() != static_cast<std::size_t>(K) || t.kernels.c.size() != static_cast<std::size_t>(K))
      throw std::invalid_argument("sweep kernels must be aligned");
    for (int k = 0; k < K; ++k) {
      const int kind = t.kernels.kind[k];
      const int limit = kind == 0 ? data.n_cols : data.n_diag;
      if (kind < 0 || kind > 2 || t.kernels.p[k] < 0 || t.kernels.p[k] >= limit ||
          (kind == 0 && (t.kernels.q[k] < 0 || t.kernels.q[k] >= limit)))
        throw std::invalid_argument("sweep kernel out of range");
    }
    t.rows = int32_vector(d, "rows");
    t.columns = int32_vector(d, "columns");
    t.burden = int32_vector(d, "burden");
    t.new_burden = int32_vector(d, "new_burden");
    t.annotation = nb::cast<int>(d["annotation"]);
    for (int k : t.rows)
      if (k < 0 || k >= K || t.kernels.kind[k] != 0)
        throw std::invalid_argument("extension rows must be burden or cross kernels");
    for (int k : t.columns)
      if (k < 0 || k >= K) throw std::invalid_argument("sweep column out of range");
    const std::size_t B = t.burden.size();
    for (int column : t.burden)
      if (column < 0 || column >= data.n_cols) throw std::invalid_argument("burden column out of range");
    for (int position : t.new_burden)
      if (position < 0 || static_cast<std::size_t>(position) >= B)
        throw std::invalid_argument("new burden position out of range");
    if (t.annotation >= data.n_annot) throw std::invalid_argument("annotation out of range");
    const bool base = t.rows.empty();
    const std::size_t n_rows = base ? K : t.rows.size();
    const std::size_t nb = base ? B : t.new_burden.size();
    t.pair = sized<Writable>(d, "pair",
                             genes * (base ? K * (K + 1) / 2 : n_rows * t.columns.size()), true);
    t.trace = sized<Writable>(d, "trace", genes * n_rows, true);
    t.quad = sized<Writable>(d, "quad", genes * n_rows, true);
    t.gram = sized<Writable>(d, "gram", genes * (base ? B * (B + 1) / 2 : nb * B), true);
    t.beta = sized<Writable>(d, "beta", genes * nb, true);
    if (t.annotation >= 0) {
      t.total_weights = sized<Writable>(d, "total_weights", genes * K, false);
      t.annot_weights = sized<Writable>(d, "annot_weights", genes * K, false);
      t.annot_het = sized<Writable>(d, "annot_het", genes, false);
    }
    targets.push_back(std::move(t));
  }
  nb::gil_scoped_release release;
  kasm::gene_sweep(data, targets, trace_only);
}

using OutInt32s = nb::ndarray<std::int32_t, nb::c_contig, nb::device::cpu>;
using OutInts = nb::ndarray<std::int64_t, nb::c_contig, nb::device::cpu>;
using OutBytes = nb::ndarray<std::uint8_t, nb::c_contig, nb::device::cpu>;

// The panel arrays a gene's LD is read from, checked as gene_sweep checks them.
kasm::PanelArrays panel_arrays(const nb::dict& d, const std::int64_t* gene_offset, std::size_t genes,
                               std::size_t rows) {
  kasm::PanelArrays p;
  p.located = sized<Int32s>(d, "located", rows, false);
  p.scale = sized<Doubles>(d, "scale", rows, false);
  Ints row_offset = exact<Ints>(d["row_offset"], "row_offset");
  if (row_offset.size() < 1) throw std::invalid_argument("invalid panel block offsets");
  const std::size_t blocks = row_offset.size() - 1;
  p.block = sized<Int32s>(d, "block", genes, false);
  p.row_offset = row_offset.data();
  p.indptr_offset = sized<Ints>(d, "indptr_offset", blocks + 1, false);
  p.nnz_offset = sized<Ints>(d, "nnz_offset", blocks + 1, false);
  Int32s indptr = exact<Int32s>(d["indptr"], "indptr");
  Int32s indices = exact<Int32s>(d["indices"], "indices");
  Doubles values = exact<Doubles>(d["data"], "data");
  Doubles mean = exact<Doubles>(d["mean"], "mean");
  p.indptr = indptr.data();
  p.indices = indices.data();
  p.data = values.data();
  p.mean = mean.data();
  for (std::size_t g = 0; g < genes; ++g) {
    const std::int32_t b = p.block[g];
    if (b < 0) {
      for (std::int64_t i = gene_offset[g]; i < gene_offset[g + 1]; ++i)
        if (p.located[i] >= 0) throw std::invalid_argument("panel row out of range");
      continue;
    }
    if (static_cast<std::size_t>(b) >= blocks) throw std::invalid_argument("invalid panel block");
    const std::int64_t r0 = p.row_offset[b], r1 = p.row_offset[b + 1];
    const std::int64_t p0 = p.indptr_offset[b], z0 = p.nnz_offset[b];
    if (r0 < 0 || r1 < r0 || r1 > static_cast<std::int64_t>(mean.size()) || p0 < 0 ||
        p0 + (r1 - r0) + 1 > static_cast<std::int64_t>(indptr.size()))
      throw std::invalid_argument("invalid panel block offsets");
    const std::int32_t* ip = p.indptr + p0;
    if (ip[0] != 0 || z0 < 0 || z0 + ip[r1 - r0] > static_cast<std::int64_t>(values.size()) ||
        z0 + ip[r1 - r0] > static_cast<std::int64_t>(indices.size()))
      throw std::invalid_argument("invalid panel block entries");
    for (std::int64_t i = gene_offset[g]; i < gene_offset[g + 1]; ++i)
      if (p.located[i] >= r1 - r0) throw std::invalid_argument("panel row out of range");
  }
  return p;
}

std::vector<int> int64_vector(const nb::dict& d, const char* key) {
  return to_ints(exact<Ints>(d[key], key));
}

// One kernel's arrays and outputs over the CovarData's genes, checked.
kasm::CovarKernel covar_kernel(const nb::dict& k, const kasm::CovarData& data) {
  const std::size_t genes = static_cast<std::size_t>(data.n_genes);
  const std::size_t rows = static_cast<std::size_t>(data.n_rows);
  kasm::CovarKernel kernel;
  kernel.with_indep = nb::cast<bool>(k["with_indep"]);
  kernel.indptr = sized<Ints>(k, "kernel_indptr", rows + 1, false);
  Int32s kernel_indices = exact<Int32s>(k["kernel_indices"], "kernel_indices");
  kernel.indices = kernel_indices.data();
  // Each gene's kernel rows stay inside the index buffer and its own columns.
  if (kernel.indptr[0] != 0 ||
      kernel.indptr[rows] != static_cast<std::int64_t>(kernel_indices.size()))
    throw std::invalid_argument("invalid covar kernel offsets");
  for (std::size_t i = 0; i < rows; ++i)
    if (kernel.indptr[i + 1] < kernel.indptr[i])
      throw std::invalid_argument("invalid covar kernel offsets");
  for (std::size_t g = 0; g < genes; ++g) {
    const std::int64_t n = data.gene_offset[g + 1] - data.gene_offset[g];
    for (std::int64_t t = kernel.indptr[data.gene_offset[g]];
         t < kernel.indptr[data.gene_offset[g + 1]]; ++t)
      if (kernel.indices[t] < 0 || kernel.indices[t] >= n)
        throw std::invalid_argument("covar kernel column out of range");
  }
  const std::size_t added = kernel.with_indep ? 2 : 1, width = data.n_base + added;
  kernel.pair_trace = sized<Writable>(k, "pair_trace", genes * added * width, false);
  kernel.trace = sized<Writable>(k, "trace", genes * added, false);
  kernel.quadform = sized<Writable>(k, "quadform", genes * added, false);
  kernel.numerator = sized<Writable>(k, "numerator_weights", genes * width, false);
  kernel.denominator = sized<Writable>(k, "denominator_weights", genes * width, false);
  kernel.pair_counts = sized<OutInts>(k, "pair_counts", genes, false);
  kernel.eligible = sized<OutBytes>(k, "eligible", genes, false);
  // Grouped genes: every member's group indexes within its gene and, in a
  // split gene, so does its subgroup, which sits inside one group.
  kernel.grouped = sized<Bytes>(k, "kernel_grouped", genes, true);
  kernel.group = sized<Int32s>(k, "kernel_group", rows, kernel.grouped == nullptr);
  kernel.subgroup = sized<Int32s>(k, "kernel_subgroup", rows, true);
  if (kernel.subgroup != nullptr && kernel.grouped == nullptr)
    throw std::invalid_argument("covar kernel subgroups need groups");
  std::vector<std::int32_t> owner;
  for (std::size_t g = 0; kernel.grouped != nullptr && g < genes; ++g) {
    if (!kernel.grouped[g]) continue;
    const std::int64_t off = data.gene_offset[g], n = data.gene_offset[g + 1] - off;
    const std::int32_t* group = kernel.group + off;
    for (std::int64_t i = 0; i < n; ++i)
      if (group[i] < -1 || group[i] >= n)
        throw std::invalid_argument("covar kernel group out of range");
    if (kernel.subgroup == nullptr) continue;
    const std::int32_t* sub = kernel.subgroup + off;
    const bool split = std::any_of(sub, sub + n, [](std::int32_t s) { return s >= 0; });
    owner.assign(n, -1);
    for (std::int64_t i = 0; i < n; ++i) {
      if (sub[i] < -1 || sub[i] >= n || (split && (sub[i] >= 0) != (group[i] >= 0)))
        throw std::invalid_argument("covar kernel subgroup out of range");
      if (sub[i] < 0) continue;
      if (owner[sub[i]] >= 0 && owner[sub[i]] != group[i])
        throw std::invalid_argument("covar kernel subgroups must sit inside groups");
      owner[sub[i]] = group[i];
    }
  }
  // A window kernel: its grouped genes' members, each once and then -1,
  // in order of group and position with reach nondecreasing along a group.
  kernel.position = sized<Doubles>(k, "kernel_position", rows, true);
  kernel.start = sized<Doubles>(k, "kernel_start", rows, kernel.position == nullptr);
  kernel.reach = sized<Doubles>(k, "kernel_reach", rows, kernel.position == nullptr);
  kernel.order = sized<Int32s>(k, "kernel_order", rows, kernel.position == nullptr);
  if (kernel.position == nullptr) {
    if (kernel.start != nullptr || kernel.reach != nullptr || kernel.order != nullptr)
      throw std::invalid_argument("covar kernel windows need positions");
    return kernel;
  }
  if (kernel.grouped == nullptr || kernel.subgroup != nullptr)
    throw std::invalid_argument("covar kernel windows need groups and no subgroups");
  std::vector<char> seen;
  for (std::size_t g = 0; g < genes; ++g) {
    const std::int64_t off = data.gene_offset[g], n = data.gene_offset[g + 1] - off;
    const std::int32_t* order = kernel.order + off;
    std::int64_t members = 0;
    for (std::int64_t i = 0; kernel.grouped[g] && i < n; ++i) members += kernel.group[off + i] >= 0;
    seen.assign(n, 0);
    for (std::int64_t k = 0; k < n; ++k) {
      if (k >= members || !kernel.grouped[g]) {
        if (order[k] != -1) throw std::invalid_argument("covar kernel window order out of range");
        continue;
      }
      const std::int32_t x = order[k];
      if (x < 0 || x >= n || seen[x] || kernel.group[off + x] < 0)
        throw std::invalid_argument("covar kernel window order out of range");
      seen[x] = 1;
      const double p = kernel.position[off + x], start = kernel.start[off + x],
                   reach = kernel.reach[off + x];
      if (!std::isfinite(p) || !std::isfinite(start) || std::isnan(reach))
        throw std::invalid_argument("covar kernel window positions must be finite");
      if (k == 0) continue;
      const std::int64_t y = off + order[k - 1];
      if (kernel.group[y] > kernel.group[off + x] ||
          (kernel.group[y] == kernel.group[off + x] &&
           (kernel.position[y] > p || kernel.start[y] > start || kernel.reach[y] > reach)))
        throw std::invalid_argument("covar kernel window order is not sorted");
    }
  }
  return kernel;
}

void covar_moments(nb::dict d) {
  kasm::CovarData data;
  Ints gene_offset = exact<Ints>(d["gene_offset"], "gene_offset");
  Doubles burden = exact<Doubles>(d["burden"], "burden");
  Doubles diag = exact<Doubles>(d["diag"], "diag");
  if (gene_offset.size() < 1 || burden.ndim() != 2 || diag.ndim() != 2)
    throw std::invalid_argument("invalid covar design");
  const std::size_t genes = gene_offset.size() - 1;
  const std::size_t rows = static_cast<std::size_t>(gene_offset.data()[genes]);
  if (gene_offset.data()[0] != 0 || burden.shape(1) != rows || diag.shape(1) != rows)
    throw std::invalid_argument("covar arrays must cover every gene's variants");
  for (std::size_t g = 0; g < genes; ++g)
    if (gene_offset.data()[g + 1] < gene_offset.data()[g])
      throw std::invalid_argument("gene offsets must not decrease");
  data.n_genes = static_cast<int>(genes);
  data.n_rows = static_cast<std::int64_t>(rows);
  data.n_burden = static_cast<int>(burden.shape(0));
  data.n_diag = static_cast<int>(diag.shape(0));
  data.n_base = nb::cast<int>(d["n_base"]);
  data.gene_offset = gene_offset.data();
  data.burden = burden.data();
  data.diag = diag.data();
  data.panel = panel_arrays(d, data.gene_offset, genes, rows);
  data.beta = sized<Doubles>(d, "beta", rows, false);
  data.burden_index = int64_vector(d, "burden_index");
  data.cross_left = int64_vector(d, "cross_left");
  data.cross_right = int64_vector(d, "cross_right");
  data.cross_index = int64_vector(d, "cross_index");
  data.diag_index = int64_vector(d, "diag_index");
  data.independent_index = int64_vector(d, "independent_index");
  data.independent_column = int64_vector(d, "independent_column");
  const int nb_ = data.n_base, B = data.n_burden, nd = data.n_diag;
  auto in_base = [&](int k) { return k >= 0 && k < nb_; };
  if (data.burden_index.size() != static_cast<std::size_t>(B) ||
      data.diag_index.size() != static_cast<std::size_t>(nd) ||
      data.cross_left.size() != data.cross_index.size() ||
      data.cross_right.size() != data.cross_index.size() ||
      data.independent_index.size() != data.independent_column.size())
    throw std::invalid_argument("covar kernel positions must be aligned");
  for (int k : data.burden_index)
    if (!in_base(k)) throw std::invalid_argument("covar kernel position out of range");
  for (std::size_t c = 0; c < data.cross_index.size(); ++c)
    if (!in_base(data.cross_index[c]) || data.cross_left[c] < 0 || data.cross_left[c] >= B ||
        data.cross_right[c] < 0 || data.cross_right[c] >= B)
      throw std::invalid_argument("covar kernel position out of range");
  for (int k : data.diag_index)
    if (!in_base(k)) throw std::invalid_argument("covar kernel position out of range");
  for (std::size_t q = 0; q < data.independent_index.size(); ++q)
    if (!in_base(data.independent_index[q]) || data.independent_column[q] < 0 ||
        data.independent_column[q] >= nd)
      throw std::invalid_argument("covar kernel position out of range");
  for (nb::handle kernel : nb::cast<nb::list>(d["kernels"]))
    data.kernels.push_back(covar_kernel(nb::cast<nb::dict>(kernel), data));
  nb::gil_scoped_release release;
  kasm::covar_moments(data);
}

// One gene's LD, R = S - m m', as a dense matrix over its variants.
void dense_ldm(nb::dict d, Writable out) {
  const std::size_t n = exact<Int32s>(d["located"], "located").size();
  if (out.ndim() != 2 || out.shape(0) != n || out.shape(1) != n)
    throw std::invalid_argument("dense LD output must be n x n");
  const std::int64_t gene_offset[2] = {0, static_cast<std::int64_t>(n)};
  const kasm::PanelArrays panel = panel_arrays(d, gene_offset, 1, n);
  nb::gil_scoped_release release;
  std::vector<int> inv, row_ptr, col;
  std::vector<double> val, md;
  kasm::align_gene(panel, 0, static_cast<int>(n), 0, inv, row_ptr, col, val, md);
  double* a = out.data();
  for (std::size_t i = 0; i < n; ++i) {
    double* row = a + i * n;
    for (std::size_t j = 0; j < n; ++j) row[j] = -(md[i] * md[j]);
    for (int t = row_ptr[i]; t < row_ptr[i + 1]; ++t) row[col[t]] += val[t];
  }
}

// A CSR triple (indptr, indices, data) over `rows` rows: 32- or 64-bit
// offsets into 32- or 64-bit columns counted from first_column, and the
// values. views holds the arrays the rows point into.
struct CsrViews {
  Int32s narrow_indptr, narrow_indices;
  Ints wide_indptr, wide_indices;
  Doubles data;
};

kasm::KernelRows kernel_rows(nb::handle csr, std::size_t rows, std::int64_t first_column,
                             CsrViews& views) {
  nb::tuple triple = nb::cast<nb::tuple>(csr);
  if (triple.size() != 3) throw std::invalid_argument("covar kernel rows are CSR triples");
  kasm::KernelRows kernel;
  kernel.first_column = first_column;
  std::size_t n_offsets = 0, n_indices = 0;
  if (nb::try_cast<Int32s>(triple[0], views.narrow_indptr, false)) {
    kernel.indptr = views.narrow_indptr.data();
    n_offsets = views.narrow_indptr.size();
  } else {
    views.wide_indptr = exact<Ints>(triple[0], "indptr");
    kernel.indptr = views.wide_indptr.data();
    kernel.wide_indptr = true;
    n_offsets = views.wide_indptr.size();
  }
  if (nb::try_cast<Int32s>(triple[1], views.narrow_indices, false)) {
    kernel.indices = views.narrow_indices.data();
    n_indices = views.narrow_indices.size();
  } else {
    views.wide_indices = exact<Ints>(triple[1], "indices");
    kernel.indices = views.wide_indices.data();
    kernel.wide_indices = true;
    n_indices = views.wide_indices.size();
  }
  views.data = exact<Doubles>(triple[2], "data");
  kernel.data = views.data.data();
  const auto last = static_cast<std::int64_t>(rows);
  if (n_offsets != rows + 1 || views.data.size() != n_indices || kernel.offset(0) < 0 ||
      kernel.offset(last) > static_cast<std::int64_t>(n_indices))
    throw std::invalid_argument("covar kernel CSR arrays are inconsistent");
  for (std::int64_t i = 0; i < last; ++i)
    if (kernel.offset(i + 1) < kernel.offset(i))
      throw std::invalid_argument("covar kernel row offsets must not decrease");
  return kernel;
}

// One covar kernel's canonical pattern over consecutive genes: its pairs
// and, for a grouped kernel, its minus pairs, both CSR triples over the
// genes' rows with columns counted from first_column; grouped (genes) and
// group (rows) mark a grouped kernel, subgroup (rows) splits it, and
// position, start and reach (rows) make it a window kernel. Returns
// (indptr, gene-local indices, the window's member order or None, failure,
// row), where failure is 0 or the first check a row fails.
nb::tuple covar_kernel_pattern(Ints gene_offset, nb::handle pairs, std::int64_t first_column,
                               Bytes support, nb::handle minus, std::optional<Bytes> grouped,
                               std::optional<Int32s> group, std::optional<Int32s> subgroup,
                               std::optional<Doubles> position, std::optional<Doubles> start,
                               std::optional<Doubles> reach) {
  if (gene_offset.size() < 1 || gene_offset.data()[0] != 0)
    throw std::invalid_argument("invalid gene offsets");
  const std::size_t genes = gene_offset.size() - 1;
  for (std::size_t g = 0; g < genes; ++g)
    if (gene_offset.data()[g + 1] < gene_offset.data()[g])
      throw std::invalid_argument("gene offsets must not decrease");
  const std::size_t rows = static_cast<std::size_t>(gene_offset.data()[genes]);
  if (support.size() != rows)
    throw std::invalid_argument("covar kernel support must cover every row");
  if (grouped.has_value() != group.has_value() || grouped.has_value() == minus.is_none() ||
      (subgroup && !grouped) || (grouped && (grouped->size() != genes || group->size() != rows)) ||
      (subgroup && subgroup->size() != rows))
    throw std::invalid_argument("covar kernel groups must cover every gene");
  if (position.has_value() != start.has_value() || position.has_value() != reach.has_value() ||
      (position && (!grouped || subgroup || position->size() != rows || start->size() != rows ||
                    reach->size() != rows)))
    throw std::invalid_argument("covar kernel windows must cover every row of a grouped kernel");
  // A window's members are sorted by position and reach, which must be
  // numbers.
  for (std::size_t g = 0; position && g < genes; ++g) {
    if (!grouped->data()[g]) continue;
    for (std::int64_t r = gene_offset.data()[g]; r < gene_offset.data()[g + 1]; ++r)
      if (group->data()[r] >= 0 &&
          (!std::isfinite(position->data()[r]) || !std::isfinite(start->data()[r]) ||
           std::isnan(reach->data()[r])))
        throw std::invalid_argument("covar kernel window positions must be finite");
  }
  CsrViews pair_views, minus_views;
  const kasm::KernelRows pair_rows = kernel_rows(pairs, rows, first_column, pair_views);
  std::optional<kasm::KernelRows> minus_rows;
  if (!minus.is_none()) minus_rows = kernel_rows(minus, rows, first_column, minus_views);
  std::vector<std::int64_t> out_indptr;
  std::vector<std::int32_t> out_indices, out_order;
  kasm::KernelCheck check;
  {
    nb::gil_scoped_release release;
    check = kasm::covar_kernel_pattern(
        static_cast<int>(genes), gene_offset.data(), pair_rows,
        minus_rows ? &*minus_rows : nullptr, support.data(), grouped ? grouped->data() : nullptr,
        group ? group->data() : nullptr, subgroup ? subgroup->data() : nullptr,
        position ? position->data() : nullptr, start ? start->data() : nullptr,
        reach ? reach->data() : nullptr, out_indptr, out_indices, out_order);
  }
  nb::object order = nb::none();
  if (position) order = nb::cast(owned_vector(std::move(out_order)));
  return nb::make_tuple(owned_vector(std::move(out_indptr)), owned_vector(std::move(out_indices)),
                        order, check.failure, check.row);
}

// Per listed gene, c' R+ c and the rank of R+ for R = diag(d) - z z' on the
// gene's rows: (value, rank, status), status as kasm::PinvQuadform's.
nb::tuple rank_one_pinv_quadforms(Doubles d, Doubles z, Doubles c, Ints gene_offset, Ints genes,
                                  double rtol) {
  if (gene_offset.size() < 1 || gene_offset.data()[0] != 0)
    throw std::invalid_argument("invalid gene offsets");
  const std::int64_t* offset = gene_offset.data();
  const std::size_t n_genes = gene_offset.size() - 1;
  for (std::size_t g = 0; g < n_genes; ++g)
    if (offset[g + 1] < offset[g]) throw std::invalid_argument("gene offsets must not decrease");
  const std::size_t rows = static_cast<std::size_t>(offset[n_genes]);
  if (d.size() != rows || z.size() != rows || c.size() != rows)
    throw std::invalid_argument("d, z and c must cover every gene's rows");
  for (std::size_t i = 0; i < genes.size(); ++i)
    if (genes.data()[i] < 0 || static_cast<std::size_t>(genes.data()[i]) >= n_genes)
      throw std::invalid_argument("genes must index gene offsets");
  std::vector<double> value(genes.size());
  std::vector<std::int64_t> rank(genes.size());
  std::vector<std::int8_t> status(genes.size());
  {
    nb::gil_scoped_release release;
    for (std::size_t i = 0; i < genes.size(); ++i) {
      const std::int64_t g = genes.data()[i], start = offset[g];
      const kasm::PinvQuadform result = kasm::rank_one_pinv_quadform(
          d.data() + start, z.data() + start, c.data() + start,
          static_cast<int>(offset[g + 1] - start), rtol);
      value[i] = result.value;
      rank[i] = result.rank;
      status[i] = static_cast<std::int8_t>(result.status);
    }
  }
  return nb::make_tuple(owned_vector(std::move(value)), owned_vector(std::move(rank)),
                        owned_vector(std::move(status)));
}

// Every gene's scaled LD, R = S - m m', aligned to its variants: the sparse
// part as one block-diagonal CSR over all rows and the rank-one vector m.
nb::tuple aligned_ld(nb::dict d) {
  Ints gene_offset = exact<Ints>(d["gene_offset"], "gene_offset");
  if (gene_offset.size() < 1 || gene_offset.data()[0] != 0)
    throw std::invalid_argument("invalid gene offsets");
  const std::size_t genes = gene_offset.size() - 1;
  for (std::size_t g = 0; g < genes; ++g)
    if (gene_offset.data()[g + 1] < gene_offset.data()[g])
      throw std::invalid_argument("gene offsets must not decrease");
  const std::size_t rows = static_cast<std::size_t>(gene_offset.data()[genes]);
  if (rows > static_cast<std::size_t>(INT32_MAX))
    throw std::invalid_argument("too many variants for 32-bit column indices");
  const kasm::PanelArrays panel = panel_arrays(d, gene_offset.data(), genes, rows);
  std::vector<std::int64_t> indptr(rows + 1, 0);
  std::vector<std::int32_t> indices;
  std::vector<double> values, mean(rows, 0.0);
  {
    nb::gil_scoped_release release;
    std::vector<int> inv, row_ptr, col;
    std::vector<double> val, md;
    for (std::size_t g = 0; g < genes; ++g) {
      const std::int64_t off = gene_offset.data()[g];
      const int n = static_cast<int>(gene_offset.data()[g + 1] - off);
      kasm::align_gene(panel, static_cast<int>(g), n, off, inv, row_ptr, col, val, md);
      for (int i = 0; i < n; ++i) {
        const std::size_t first = indices.size();
        for (int t = row_ptr[i]; t < row_ptr[i + 1]; ++t) {
          indices.push_back(static_cast<std::int32_t>(off + col[t]));
          values.push_back(val[t]);
        }
        // Columns ascend within a row, as in SciPy's canonical CSR. Variants
        // in panel order already do; insertion sort orders any others.
        for (std::size_t t = first + 1; t < indices.size(); ++t)
          for (std::size_t s = t; s > first && indices[s - 1] > indices[s]; --s) {
            std::swap(indices[s - 1], indices[s]);
            std::swap(values[s - 1], values[s]);
          }
        indptr[off + i + 1] = static_cast<std::int64_t>(indices.size());
        mean[off + i] = md[i];
      }
    }
  }
  return nb::make_tuple(owned_vector(std::move(indptr)), owned_vector(std::move(indices)),
                        owned_vector(std::move(values)), owned_vector(std::move(mean)));
}

// S x for a CSR matrix S with n_cols columns and a vector or row-major matrix
// x. Each output sums its row's products in stored order starting from zero,
// exactly as SciPy's csr_matvec and csr_matvecs do.
template <class I>
OutDoubles sparse_product(nb::ndarray<const I, nb::c_contig, nb::device::cpu> indptr,
                          nb::ndarray<const I, nb::c_contig, nb::device::cpu> indices,
                          Doubles data, Doubles x, std::int64_t n_cols) {
  if (indptr.ndim() != 1 || indptr.size() < 1 || indices.ndim() != 1 || data.ndim() != 1)
    throw std::invalid_argument("sparse_product needs one-dimensional CSR arrays");
  if ((x.ndim() != 1 && x.ndim() != 2) || static_cast<std::int64_t>(x.shape(0)) != n_cols)
    throw std::invalid_argument("dimension mismatch");
  const std::size_t rows = indptr.size() - 1, k = x.ndim() == 2 ? x.shape(1) : 1;
  const I* p = indptr.data();
  const I* j = indices.data();
  const double* a = data.data();
  const double* xv = x.data();
  const auto entries = static_cast<std::int64_t>(std::min(indices.size(), data.size()));
  if (p[0] < 0) throw std::invalid_argument("invalid CSR row offsets");
  for (std::size_t i = 0; i < rows; ++i)
    if (p[i + 1] < p[i]) throw std::invalid_argument("invalid CSR row offsets");
  if (static_cast<std::int64_t>(p[rows]) > entries)
    throw std::invalid_argument("invalid CSR row offsets");
  for (std::int64_t t = p[0]; t < static_cast<std::int64_t>(p[rows]); ++t)
    if (j[t] < 0 || static_cast<std::int64_t>(j[t]) >= n_cols)
      throw std::invalid_argument("invalid CSR column index");
  std::vector<double> y(rows * k, 0.0);
  {
    nb::gil_scoped_release release;
    if (x.ndim() == 1) {
      for (std::size_t i = 0; i < rows; ++i) {
        double sum = 0.0;
        for (I t = p[i]; t < p[i + 1]; ++t) sum += a[t] * xv[j[t]];
        y[i] = sum;
      }
    } else {
      for (std::size_t i = 0; i < rows; ++i) {
        double* yi = y.data() + i * k;
        for (I t = p[i]; t < p[i + 1]; ++t) {
          const double v = a[t];
          const double* xj = xv + static_cast<std::size_t>(j[t]) * k;
          for (std::size_t c = 0; c < k; ++c) yi[c] += v * xj[c];
        }
      }
    }
  }
  if (x.ndim() == 1) return to_array(std::move(y), {rows});
  return to_array(std::move(y), {rows, k});
}

// The Arrow C data and stream interfaces, as the Arrow specification lays
// them out.
#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE
struct ArrowSchema {
  const char* format;
  const char* name;
  const char* metadata;
  std::int64_t flags;
  std::int64_t n_children;
  ArrowSchema** children;
  ArrowSchema* dictionary;
  void (*release)(ArrowSchema*);
  void* private_data;
};
struct ArrowArray {
  std::int64_t length;
  std::int64_t null_count;
  std::int64_t offset;
  std::int64_t n_buffers;
  std::int64_t n_children;
  const void** buffers;
  ArrowArray** children;
  ArrowArray* dictionary;
  void (*release)(ArrowArray*);
  void* private_data;
};
#endif
#ifndef ARROW_C_STREAM_INTERFACE
#define ARROW_C_STREAM_INTERFACE
struct ArrowArrayStream {
  int (*get_schema)(ArrowArrayStream*, ArrowSchema*);
  int (*get_next)(ArrowArrayStream*, ArrowArray*);
  const char* (*get_last_error)(ArrowArrayStream*);
  void (*release)(ArrowArrayStream*);
  void* private_data;
};
#endif

// A string column, such as a Polars Series, read in place through its Arrow
// PyCapsule stream: one view per item, a null read as empty. The views stay
// valid while this object lives; it must be destroyed holding the GIL.
class StringColumn {
 public:
  explicit StringColumn(nb::handle column) {
    if (!nb::hasattr(column, "__arrow_c_stream__"))
      throw std::invalid_argument("expected a string column with an Arrow stream");
    capsule_ = column.attr("__arrow_c_stream__")();
    auto* stream = static_cast<ArrowArrayStream*>(
        PyCapsule_GetPointer(capsule_.ptr(), "arrow_array_stream"));
    if (stream == nullptr) throw nb::python_error();
    ArrowSchema schema;
    if (stream->get_schema(stream, &schema) != 0) fail(stream);
    const std::string format = schema.format ? schema.format : "";
    schema.release(&schema);
    if (format != "vu" && format != "u" && format != "U")
      throw std::invalid_argument("expected a string column, not Arrow format '" + format + "'");
    std::size_t total = 0;
    for (;;) {
      ArrowArray array;
      if (stream->get_next(stream, &array) != 0) fail(stream);
      if (array.release == nullptr) break;
      arrays_.held.push_back(array);
      total += static_cast<std::size_t>(array.length);
    }
    items_.resize(total);
    std::string_view* out = items_.data();
    for (const ArrowArray& array : arrays_.held) {
      if (format == "vu") read_views(array, out);
      else if (format == "u") read_offsets<std::int32_t>(array, out);
      else read_offsets<std::int64_t>(array, out);
      out += array.length;
    }
  }

  const std::string_view* data() const { return items_.data(); }
  std::int64_t size() const { return static_cast<std::int64_t>(items_.size()); }

 private:
  // Arrays from the stream, released when the column goes, even if it is
  // never fully built.
  struct Held {
    std::vector<ArrowArray> held;
    Held() = default;
    Held(const Held&) = delete;
    Held& operator=(const Held&) = delete;
    ~Held() {
      for (ArrowArray& array : held)
        if (array.release) array.release(&array);
    }
  };

  [[noreturn]] static void fail(ArrowArrayStream* stream) {
    const char* message = stream->get_last_error ? stream->get_last_error(stream) : nullptr;
    throw std::runtime_error(std::string("cannot read the Arrow stream: ") +
                             (message ? message : "unknown error"));
  }

  static bool valid(const ArrowArray& array, std::int64_t at) {
    const auto* bits = static_cast<const std::uint8_t*>(array.buffers[0]);
    return array.null_count == 0 || bits == nullptr || ((bits[at >> 3] >> (at & 7)) & 1);
  }

  // Utf8View: 16-byte views, the string inline when at most 12 bytes long,
  // else a prefix, a data buffer index and an offset in it.
  static void read_views(const ArrowArray& array, std::string_view* out) {
    const std::int64_t n_data = array.n_buffers - 3;
    if (n_data < 0) throw std::invalid_argument("malformed Arrow string view array");
    const auto* views = static_cast<const std::uint8_t*>(array.buffers[1]);
    const auto* sizes = static_cast<const std::int64_t*>(array.buffers[array.n_buffers - 1]);
    for (std::int64_t i = 0; i < array.length; ++i) {
      const std::int64_t at = array.offset + i;
      if (!valid(array, at)) {
        out[i] = {};
        continue;
      }
      const std::uint8_t* view = views + 16 * at;
      std::int32_t length;
      std::memcpy(&length, view, 4);
      if (length <= 12) {
        out[i] = {reinterpret_cast<const char*>(view + 4),
                  static_cast<std::size_t>(std::max(length, 0))};
        continue;
      }
      std::int32_t buffer, offset;
      std::memcpy(&buffer, view + 8, 4);
      std::memcpy(&offset, view + 12, 4);
      if (buffer < 0 || buffer >= n_data || offset < 0 ||
          static_cast<std::int64_t>(offset) + length > sizes[buffer])
        throw std::invalid_argument("malformed Arrow string view");
      out[i] = {static_cast<const char*>(array.buffers[2 + buffer]) + offset,
                static_cast<std::size_t>(length)};
    }
  }

  // Utf8 and LargeUtf8: n + 1 offsets into one data buffer.
  template <class Offset>
  static void read_offsets(const ArrowArray& array, std::string_view* out) {
    const auto* offsets = static_cast<const Offset*>(array.buffers[1]) + array.offset;
    const char* chars = static_cast<const char*>(array.buffers[2]);
    for (std::int64_t i = 0; i < array.length; ++i) {
      if (!valid(array, array.offset + i) || offsets[i + 1] <= offsets[i]) {
        out[i] = {};
        continue;
      }
      out[i] = {chars + offsets[i], static_cast<std::size_t>(offsets[i + 1] - offsets[i])};
    }
  }

  nb::object capsule_;
  Held arrays_;
  std::vector<std::string_view> items_;
};

std::int64_t check_variant_ids(nb::handle ids, OutBytes bad) {
  const StringColumn column(ids);
  if (bad.size() != static_cast<std::size_t>(column.size()))
    throw std::invalid_argument("one flag per ID is required");
  nb::gil_scoped_release release;
  return kasm::check_variant_ids(column.data(), column.size(), bad.data());
}

void variant_order(nb::handle ids, std::optional<Int32s> gene, OutInts order) {
  const StringColumn column(ids);
  const std::int64_t n = column.size();
  if (static_cast<std::int64_t>(order.size()) != n ||
      (gene && static_cast<std::int64_t>(gene->size()) != n))
    throw std::invalid_argument("one order slot and gene code per ID are required");
  if (gene)
    for (std::int64_t i = 0; i < n; ++i)
      if (gene->data()[i] < -1 || gene->data()[i] >= n)
        throw std::invalid_argument("gene codes must lie in [-1, n)");
  nb::gil_scoped_release release;
  kasm::variant_order(column.data(), n, gene ? gene->data() : nullptr, order.data());
}

void match_panel_ids(nb::bytes panel, Ints begin, Ints end, nb::handle requested,
                     Ints gene_offset, OutInts n_ids, OutInt32s located) {
  const StringColumn column(requested);
  const std::int64_t n = column.size();
  const std::size_t genes = begin.size();
  if (end.size() != genes || gene_offset.size() != genes + 1 || n_ids.size() != genes ||
      static_cast<std::int64_t>(located.size()) != n || gene_offset.data()[0] != 0 ||
      gene_offset.data()[genes] != n)
    throw std::invalid_argument("panel ID inputs have inconsistent shapes");
  const std::int64_t size = static_cast<std::int64_t>(panel.size());
  for (std::size_t g = 0; g < genes; ++g)
    if (begin.data()[g] < 0 || end.data()[g] < begin.data()[g] || end.data()[g] > size ||
        gene_offset.data()[g + 1] < gene_offset.data()[g])
      throw std::invalid_argument("invalid panel ID ranges");
  nb::gil_scoped_release release;
  kasm::match_panel_ids(panel.c_str(), begin.data(), end.data(), column.data(),
                        gene_offset.data(), static_cast<int>(genes), n_ids.data(),
                        located.data());
}

void unpack_panel_blocks(nb::list payloads_in, Ints rows, Ints nnz, Ints row_at, Ints indptr_at,
                         Ints nnz_at, OutInt32s indptr, OutInt32s indices, Writable data,
                         Writable mean, OutInt32s error) {
  const std::size_t n = payloads_in.size();
  if (rows.size() != n || nnz.size() != n || row_at.size() != n || indptr_at.size() != n ||
      nnz_at.size() != n || error.size() != n || data.size() != indices.size())
    throw std::invalid_argument("panel block inputs have inconsistent shapes");
  std::vector<nb::bytes> keep;
  std::vector<const std::uint8_t*> payloads;
  for (std::size_t k = 0; k < n; ++k) {
    nb::bytes payload = nb::cast<nb::bytes>(payloads_in[k]);
    const std::int64_t r = rows.data()[k], z = nnz.data()[k];
    // Each payload must hold exactly its block, which must fit its slots.
    if (r < 0 || z < 0 ||
        static_cast<std::int64_t>(payload.size()) != 24 + (r + 1 + z) * 4 + (z + r) * 8 ||
        row_at.data()[k] < 0 || indptr_at.data()[k] < 0 || nnz_at.data()[k] < 0 ||
        row_at.data()[k] + r > static_cast<std::int64_t>(mean.size()) ||
        indptr_at.data()[k] + r + 1 > static_cast<std::int64_t>(indptr.size()) ||
        nnz_at.data()[k] + z > static_cast<std::int64_t>(indices.size()))
      throw std::invalid_argument("panel blocks do not match their payloads or buffers");
    payloads.push_back(reinterpret_cast<const std::uint8_t*>(payload.c_str()));
    keep.push_back(std::move(payload));
  }
  nb::gil_scoped_release release;
  kasm::unpack_panel_blocks(payloads, rows.data(), nnz.data(), row_at.data(), indptr_at.data(),
                            nnz_at.data(), indptr.data(), indices.data(), data.data(),
                            mean.data(), error.data());
}

double burden_derivatives(Doubles beta, Doubles packed, Doubles weights, Writable gradient,
                          Writable hessian, double rtol) {
  if (beta.ndim() != 2 || packed.ndim() != 2 || weights.ndim() != 1)
    throw std::invalid_argument("burden chi-square inputs have the wrong dimensions");
  const std::size_t B = beta.shape(1);
  if (weights.size() != B || packed.shape(0) != beta.shape(0) ||
      packed.shape(1) != B * (B + 1) / 2 || gradient.size() != B || hessian.size() != B * B)
    throw std::invalid_argument("burden chi-square inputs have inconsistent shapes");
  double value = 0.0;
  nb::gil_scoped_release release;
  kasm::burden_derivatives(beta.data(), packed.data(), static_cast<int>(beta.shape(0)),
                           static_cast<int>(B), weights.data(), rtol, &value, gradient.data(),
                           hessian.data());
  return value;
}

// A square system and its right-hand side, as vectors.
std::size_t square(const Doubles& system, const Doubles& right) {
  const std::size_t n = right.size();
  if (system.ndim() != 2 || right.ndim() != 1 || system.shape(0) != n || system.shape(1) != n)
    throw std::invalid_argument("the system must be square and match its right-hand side");
  return n;
}

nb::tuple gram_solve_step(Doubles system, Doubles right) {
  const std::size_t n = square(system, right);
  std::vector<double> matrix(system.data(), system.data() + n * n),
      vector(right.data(), right.data() + n), solution, near_singular;
  int rank = 0;
  kasm::gram_solve_step(matrix, vector, static_cast<int>(n), solution, rank, near_singular);
  return nb::make_tuple(to_array(std::move(solution), {n}), rank, near_singular);
}

// Jackknife block sums of gene-major rows, (n_blocks, channels, width).
OutDoubles block_sums(Doubles values, Doubles weight, Ints block, std::int64_t n_blocks,
                      std::optional<Int32s> column_class, std::optional<Bytes> keep) {
  if (values.ndim() != 2 || weight.ndim() != 2 || block.ndim() != 1)
    throw std::invalid_argument("values and weight must be matrices and block a vector");
  const std::size_t n = values.shape(0), width = values.shape(1), channels = weight.shape(1);
  if (weight.shape(0) != n || block.shape(0) != n)
    throw std::invalid_argument("values, weight and block must have one row per gene");
  if (n_blocks < 0) throw std::invalid_argument("n_blocks must not be negative");
  for (std::size_t g = 0; g < n; ++g)
    if (block.data()[g] >= n_blocks) throw std::invalid_argument("block labels exceed n_blocks");
  if (column_class.has_value() != keep.has_value())
    throw std::invalid_argument("column_class and keep go together");
  std::size_t classes = 0;
  if (column_class) {
    if (column_class->ndim() != 1 || column_class->shape(0) != width || keep->ndim() != 2 ||
        keep->shape(0) != n)
      throw std::invalid_argument("column_class needs one class per column, keep one row per gene");
    classes = keep->shape(1);
    for (std::size_t j = 0; j < width; ++j)
      if (column_class->data()[j] < 0 || static_cast<std::size_t>(column_class->data()[j]) >= classes)
        throw std::invalid_argument("column classes must index keep's columns");
  }
  std::vector<double> out(static_cast<std::size_t>(n_blocks) * channels * width, 0.0);
  {
    nb::gil_scoped_release release;
    kasm::block_sums(static_cast<std::int64_t>(n), static_cast<std::int64_t>(width), values.data(),
                     static_cast<std::int64_t>(channels), weight.data(), block.data(),
                     column_class ? column_class->data() : nullptr,
                     static_cast<std::int64_t>(classes), keep ? keep->data() : nullptr, out.data());
  }
  return to_array(std::move(out), {static_cast<std::size_t>(n_blocks), channels, width});
}

OutDoubles simplex_solve_step(Doubles pair, Doubles right, std::vector<std::vector<int>> groups) {
  const std::size_t n = square(pair, right);
  std::vector<char> seen(n, 0);
  if (groups.empty()) throw std::invalid_argument("at least one group is required");
  for (const auto& group : groups) {
    if (group.empty()) throw std::invalid_argument("groups must not be empty");
    for (int i : group) {
      if (i < 0 || static_cast<std::size_t>(i) >= n || seen[i])
        throw std::invalid_argument("groups must be distinct in-range indices");
      seen[i] = 1;
    }
  }
  return to_array(kasm::simplex_solve_step(std::vector<double>(pair.data(), pair.data() + n * n),
                                           std::vector<double>(right.data(), right.data() + n),
                                           groups),
                  {n});
}

// Bind the fitting core to the LAPACK routines SciPy exports. A routine whose
// signature differs from the one called here, as in an ILP64 SciPy, would
// corrupt memory, so it fails the import instead.
void bind_lapack() {
  nb::object table = nb::module_::import_("scipy.linalg.cython_lapack").attr("__pyx_capi__");
  auto bind = [&table](auto& slot, const char* name, const char* signature) {
    nb::object capsule = table[name];
    const char* exported = PyCapsule_GetName(capsule.ptr());
    if (exported == nullptr) throw nb::python_error();
    // SciPy declares its double as a Cython typedef, `d`.
    std::string normalized = exported;
    const std::string typedef_d = "__pyx_t_5scipy_6linalg_13cython_lapack_d";
    for (std::size_t at; (at = normalized.find(typedef_d)) != std::string::npos;)
      normalized.replace(at, typedef_d.size(), "double");
    if (normalized != signature)
      throw nb::import_error((std::string("scipy.linalg.cython_lapack.") + name +
                              " has signature '" + exported + "', expected '" + signature + "'")
                                 .c_str());
    void* routine = PyCapsule_GetPointer(capsule.ptr(), exported);
    if (routine == nullptr) throw nb::python_error();
    slot = reinterpret_cast<std::remove_reference_t<decltype(slot)>>(routine);
  };
  kasm::Lapack& lapack = kasm::lapack;
  bind(lapack.dpotf2, "dpotf2", "void (char *, int *, double *, int *, int *)");
  bind(lapack.dpotrs, "dpotrs", "void (char *, int *, int *, double *, int *, double *, int *, int *)");
  bind(lapack.dpocon, "dpocon",
       "void (char *, int *, double *, int *, double *, double *, double *, int *, int *)");
  bind(lapack.dgesv, "dgesv", "void (int *, int *, double *, int *, int *, double *, int *, int *)");
  bind(lapack.dgesdd, "dgesdd",
       "void (char *, int *, int *, double *, int *, double *, double *, int *, double *, int *, "
       "double *, int *, int *, int *)");
  bind(lapack.dgelsd, "dgelsd",
       "void (int *, int *, int *, double *, int *, double *, int *, double *, double *, int *, "
       "double *, int *, int *, int *)");
  bind(lapack.dlaed4, "dlaed4",
       "void (int *, int *, double *, double *, double *, double *, double *, int *)");
}

}  // namespace

NB_MODULE(_core, m) {
  bind_lapack();
  m.doc() = "Compiled numerical core for KASM.";
  m.def("fit_jobs", &fit_jobs, nb::arg("models"), nb::arg("n_parameters"), nb::arg("blocks"),
        nb::arg("starts"), nb::arg("fix_gene_coef"), nb::arg("max_iter"), nb::arg("tol"),
        "Run alternating random-effect fits for independent starts or delete blocks.");
  m.def("gram_solve_step", &gram_solve_step, nb::arg("system"), nb::arg("right"),
        "The fits' Gram solve alone, for tests: (solution, rank, near-singular conditions).");
  m.def("simplex_solve_step", &simplex_solve_step, nb::arg("pair"), nb::arg("right"),
        nb::arg("groups"), "The fits' constrained gene-coefficient solve alone, for tests.");
  m.def("block_sums", &block_sums, nb::arg("values"), nb::arg("weight"), nb::arg("block"),
        nb::arg("n_blocks"), nb::arg("column_class") = nb::none(), nb::arg("keep") = nb::none(),
        "Sum gene rows times their channel weights by jackknife block, in gene order.");
  m.def("check_variant_ids", &check_variant_ids, nb::arg("ids"), nb::arg("bad").noconvert(),
        "Flag IDs that are not canonical, nulls included; returns how many.");
  m.def("variant_order", &variant_order, nb::arg("ids"), nb::arg("gene").none(),
        nb::arg("order").noconvert(),
        "Write the rows of canonical IDs in genomic order, optionally grouped by gene.");
  m.def("match_panel_ids", &match_panel_ids, nb::arg("panel"), nb::arg("begin"), nb::arg("end"),
        nb::arg("requested"), nb::arg("gene_offset"), nb::arg("n_ids").noconvert(),
        nb::arg("located").noconvert(),
        "Match requested IDs to panel rows within each gene.");
  m.def("unpack_panel_blocks", &unpack_panel_blocks, nb::arg("payloads"), nb::arg("rows"),
        nb::arg("nnz"), nb::arg("row_at"), nb::arg("indptr_at"), nb::arg("nnz_at"),
        nb::arg("indptr").noconvert(), nb::arg("indices").noconvert(),
        nb::arg("data").noconvert(), nb::arg("mean").noconvert(), nb::arg("error").noconvert(),
        "Copy and validate stored panel blocks into concatenated CSR buffers.");
  m.def("burden_derivatives", &burden_derivatives, nb::arg("beta"), nb::arg("packed"),
        nb::arg("weights"), nb::arg("gradient").noconvert(), nb::arg("hessian").noconvert(),
        nb::arg("rtol"),
        "Total burden chi-square of a weight vector; writes its gradient and Hessian.");
  m.def("covar_moments", &covar_moments, nb::arg("data"),
        "Per-gene moments of sparse covar kernels against each gene's LD.");
  m.def("covar_kernel_pattern", &covar_kernel_pattern, nb::arg("gene_offset"), nb::arg("pairs"),
        nb::arg("first_column"), nb::arg("support"), nb::arg("minus") = nb::none(),
        nb::arg("grouped") = nb::none(), nb::arg("group") = nb::none(),
        nb::arg("subgroup") = nb::none(), nb::arg("position") = nb::none(),
        nb::arg("start") = nb::none(), nb::arg("reach") = nb::none(),
        "One covar kernel's canonical pattern over consecutive genes, with its first failure.");
  m.def("rank_one_pinv_quadforms", &rank_one_pinv_quadforms, nb::arg("d"), nb::arg("z"),
        nb::arg("c"), nb::arg("gene_offset"), nb::arg("genes"), nb::arg("rtol"),
        "Per listed gene, c' R+ c and the rank of R+ for R = diag(d) - z z' on its rows.");
  m.def("aligned_ld", &aligned_ld, nb::arg("data"),
        "Every gene's scaled LD as block-diagonal CSR arrays and the rank-one vector.");
  m.def("sparse_product", &sparse_product<std::int32_t>, nb::arg("indptr").noconvert(),
        nb::arg("indices").noconvert(), nb::arg("data"), nb::arg("x"), nb::arg("n_cols"),
        "S x for CSR arrays, summed in stored order as SciPy's CSR product.");
  m.def("sparse_product", &sparse_product<std::int64_t>, nb::arg("indptr").noconvert(),
        nb::arg("indices").noconvert(), nb::arg("data"), nb::arg("x"), nb::arg("n_cols"));
  m.def("dense_ldm", &dense_ldm, nb::arg("data"), nb::arg("out").noconvert(),
        "Write one gene's LD from the panel blocks as a dense matrix.");
  m.def("gene_sweep", &gene_sweep, nb::arg("data"), nb::arg("targets"), nb::arg("trace_only"),
        "Write per-gene sufficient statistics for every target in one LD pass.");
}
