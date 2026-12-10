// Python bindings for the compiled KASM core.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "burden.hpp"
#include "fit.hpp"
#include "sweep.hpp"

namespace nb = nanobind;

using Doubles = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using Ints = nb::ndarray<const std::int64_t, nb::c_contig, nb::device::cpu>;
using OutDoubles = nb::ndarray<nb::numpy, double>;
using Int32s = nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu>;
using Writable = nb::ndarray<double, nb::c_contig, nb::device::cpu>;

namespace {

std::vector<int> to_ints(const Ints& values) {
  std::vector<int> out(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) out[i] = static_cast<int>(values.data()[i]);
  return out;
}

OutDoubles to_array(std::vector<double> values, std::vector<std::size_t> shape) {
  auto* owned = new std::vector<double>(std::move(values));
  nb::capsule owner(owned, [](void* p) noexcept { delete static_cast<std::vector<double>*>(p); });
  return OutDoubles(owned->data(), shape.size(), shape.data(), owner);
}

// models: list of dicts with totals, blocks and index metadata.
nb::dict fit_jobs(nb::list models_in, int n_parameters, Ints blocks_in, Doubles starts,
                  bool fix_gene_coef, int max_iter, double tol, int n_threads) {
  std::vector<kasm::ModelInput> models;
  std::vector<nb::object> keep_alive;
  for (nb::handle item : models_in) {
    nb::dict d = nb::borrow<nb::dict>(item);
    kasm::ModelInput m;
    auto get = [&](const char* key) {
      Doubles array = nb::cast<Doubles>(d[key]);
      keep_alive.push_back(nb::borrow(d[key]));
      return array;
    };
    Doubles pt1 = get("pt1"), bpt1 = get("bpt1");
    m.K = static_cast<int>(pt1.shape(0));
    m.A = static_cast<int>(pt1.shape(2));
    m.n_blocks = static_cast<int>(bpt1.shape(0));
    m.pt0 = get("pt0").data();
    m.pt1 = pt1.data();
    m.tr0 = get("tr0").data();
    m.tr1 = get("tr1").data();
    m.qf0 = get("qf0").data();
    m.qf1 = get("qf1").data();
    m.bpt0 = get("bpt0").data();
    m.bpt1 = bpt1.data();
    m.btr0 = get("btr0").data();
    m.btr1 = get("btr1").data();
    m.bqf0 = get("bqf0").data();
    m.bqf1 = get("bqf1").data();
    m.kernel_group = to_ints(nb::cast<Ints>(d["kernel_group"]));
    m.overdispersion = to_ints(nb::cast<Ints>(d["overdispersion"]));
    m.loc = to_ints(nb::cast<Ints>(d["kernel_coef_loc"]));
    m.sample_size = nb::cast<double>(d["sample_size"]);
    m.weight = nb::cast<double>(d["weight"]);
    m.G = *std::max_element(m.kernel_group.begin(), m.kernel_group.end()) + 1;
    std::vector<char> is_od(m.K, 0);
    for (int i : m.overdispersion) is_od[i] = 1;
    for (int i = 0; i < m.K; ++i)
      if (!is_od[i]) m.heritable.push_back(i);
    for (int i : m.overdispersion) m.od_params.push_back(m.loc[i]);
    std::sort(m.od_params.begin(), m.od_params.end());
    m.od_params.erase(std::unique(m.od_params.begin(), m.od_params.end()), m.od_params.end());
    models.push_back(std::move(m));
  }
  std::vector<int> blocks = to_ints(blocks_in);
  const std::size_t n_jobs = blocks.size();
  const std::size_t stride = starts.ndim() == 2 ? starts.shape(1) : 0;
  kasm::FitOptions options{fix_gene_coef, max_iter, tol};
  std::vector<kasm::JobResult> results;
  {
    nb::gil_scoped_release release;
    kasm::run_jobs(models, n_parameters, blocks, starts.data(), stride, options, n_threads,
                   results);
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
// pointers.
template <class Array>
auto* sized(const nb::dict& d, const char* key, std::size_t expected, bool optional) {
  using Pointer = decltype(nb::cast<Array>(d[key]).data());
  if (!d.contains(key) || d[key].is_none()) {
    if (optional) return static_cast<Pointer>(nullptr);
    throw std::invalid_argument(std::string("missing sweep array ") + key);
  }
  Array array = nb::cast<Array>(d[key]);
  if (array.size() != expected)
    throw std::invalid_argument(std::string("sweep array ") + key + " has the wrong size");
  return array.data();
}

std::vector<int> int32_vector(const nb::dict& d, const char* key) {
  Int32s values = nb::cast<Int32s>(d[key]);
  return std::vector<int>(values.data(), values.data() + values.size());
}

void gene_sweep(nb::dict data_in, nb::list targets_in, bool trace_only, int n_threads) {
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
    Doubles annotation = nb::cast<Doubles>(data_in["annotation"]);
    if (annotation.ndim() != 2 || annotation.shape(1) != rows)
      throw std::invalid_argument("sweep annotations must cover every variant");
    data.annotation = annotation.data();
    data.n_annot = static_cast<int>(annotation.shape(0));
  }
  data.row_offset = sized<Ints>(data_in, "row_offset", genes + 1, false);
  data.indptr_offset = sized<Ints>(data_in, "indptr_offset", genes + 1, false);
  data.nnz_offset = sized<Ints>(data_in, "nnz_offset", genes + 1, false);
  Int32s indptr = nb::cast<Int32s>(data_in["indptr"]);
  Int32s indices = nb::cast<Int32s>(data_in["indices"]);
  Doubles values = nb::cast<Doubles>(data_in["data"]);
  Doubles mean = nb::cast<Doubles>(data_in["mean"]);
  data.indptr = indptr.data();
  data.indices = indices.data();
  data.data = values.data();
  data.mean = mean.data();
  // Panel blocks must lie inside the concatenated buffers, and every variant's
  // panel row inside its gene's block.
  for (std::size_t g = 0; g < genes; ++g) {
    const std::int64_t r0 = data.row_offset[g], r1 = data.row_offset[g + 1];
    const std::int64_t p0 = data.indptr_offset[g], z0 = data.nnz_offset[g];
    if (r1 < r0 || r1 > static_cast<std::int64_t>(mean.size()) || p0 < 0 ||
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
  kasm::gene_sweep(data, targets, trace_only, n_threads);
}

using Keys = nb::ndarray<const std::uint64_t, nb::c_contig, nb::device::cpu>;
using Located = nb::ndarray<std::int32_t, nb::c_contig, nb::device::cpu>;

int match_gene_keys(Keys panel, Ints panel_offset, Keys requested, Ints requested_offset,
                    Located located) {
  const int n_genes = static_cast<int>(panel_offset.size()) - 1;
  if (static_cast<int>(requested_offset.size()) - 1 != n_genes ||
      located.size() != requested.size() ||
      panel_offset.data()[n_genes] != static_cast<std::int64_t>(panel.size()) ||
      requested_offset.data()[n_genes] != static_cast<std::int64_t>(requested.size()))
    throw std::invalid_argument("gene key offsets do not match the keys");
  nb::gil_scoped_release release;
  return kasm::match_gene_keys(panel.data(), panel_offset.data(), requested.data(),
                               requested_offset.data(), n_genes, located.data());
}

void burden_chisq(Doubles beta, Doubles packed, Doubles weights, Writable values,
                  Writable gradients, double rtol, int n_threads) {
  if (beta.ndim() != 2 || packed.ndim() != 2 || weights.ndim() != 2)
    throw std::invalid_argument("burden chi-square inputs must be matrices");
  const std::size_t B = beta.shape(1), n_weights = weights.shape(0);
  if (weights.shape(1) != B || packed.shape(0) != beta.shape(0) ||
      packed.shape(1) != B * (B + 1) / 2 || values.size() != n_weights ||
      gradients.size() != n_weights * B)
    throw std::invalid_argument("burden chi-square inputs have inconsistent shapes");
  nb::gil_scoped_release release;
  kasm::burden_chisq(beta.data(), packed.data(), static_cast<int>(beta.shape(0)),
                     static_cast<int>(B), weights.data(), static_cast<int>(n_weights), rtol,
                     n_threads, values.data(), gradients.data());
}

}  // namespace

NB_MODULE(_core, m) {
  m.doc() = "Compiled numerical core for KASM.";
  m.def("fit_jobs", &fit_jobs, nb::arg("models"), nb::arg("n_parameters"), nb::arg("blocks"),
        nb::arg("starts"), nb::arg("fix_gene_coef"), nb::arg("max_iter"), nb::arg("tol"),
        nb::arg("n_threads") = 1,
        "Run alternating random-effect fits for independent starts or delete blocks.");
  m.def("match_gene_keys", &match_gene_keys, nb::arg("panel"), nb::arg("panel_offset"),
        nb::arg("requested"), nb::arg("requested_offset"), nb::arg("located"),
        "Match requested keys to panel rows within each gene.");
  m.def("burden_chisq", &burden_chisq, nb::arg("beta"), nb::arg("packed"), nb::arg("weights"),
        nb::arg("values"), nb::arg("gradients"), nb::arg("rtol"), nb::arg("n_threads") = 1,
        "Total per-gene burden chi-square of each weight row; writes the gradients.");
  m.def("gene_sweep", &gene_sweep, nb::arg("data"), nb::arg("targets"), nb::arg("trace_only"),
        nb::arg("n_threads") = 1,
        "Write per-gene sufficient statistics for every target in one LD pass.");
}
