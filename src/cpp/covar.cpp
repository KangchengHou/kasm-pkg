#include "covar.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <tuple>
#include <utility>

namespace kasm {
namespace {

// One gene's inputs that every kernel shares: its aligned LD D S D as sparse
// rows, the scaled mean m, and the rows x = [R U, U, m, beta, diag(S), 1].
struct GeneInputs {
  int n = 0, width = 0;
  std::vector<int> inv, row_ptr, col;
  std::vector<double> val, mean, x;
  std::vector<char> linked;  // whether a variant has LD off the diagonal
};

void prepare(const CovarData& d, int g, int64_t off, GeneInputs& in) {
  const int n = in.n, B = d.n_burden, width = in.width = 2 * B + 4;
  align_gene(d.panel, g, n, off, in.inv, in.row_ptr, in.col, in.val, in.mean);
  in.x.assign(static_cast<std::size_t>(n) * width, 0.0);
  in.linked.assign(n, 0);
  auto burden = [&](int i, int b) { return d.burden[static_cast<std::size_t>(b) * d.n_rows + off + i]; };
  std::vector<double> mu(B, 0.0);  // m'U
  for (int i = 0; i < n; ++i)
    for (int b = 0; b < B; ++b) mu[b] += in.mean[i] * burden(i, b);
  for (int i = 0; i < n; ++i) {
    double* x = in.x.data() + static_cast<std::size_t>(i) * width;
    for (int b = 0; b < B; ++b) {
      x[b] = -in.mean[i] * mu[b];
      x[B + b] = burden(i, b);
    }
    for (int t = in.row_ptr[i]; t < in.row_ptr[i + 1]; ++t) {
      for (int b = 0; b < B; ++b) x[b] += in.val[t] * burden(in.col[t], b);
      if (in.col[t] == i)
        x[2 * B + 2] += in.val[t];
      else
        in.linked[i] = 1;
    }
    x[2 * B] = in.mean[i];
    x[2 * B + 1] = d.beta[off + i];
    x[2 * B + 3] = 1.0;
  }
}

// One gene's kernel: its variants in an order, and each rank's partners as
// runs [start, stop) of ranks, ascending.
struct Runs {
  std::vector<int> order, rank, ptr, start, stop;
  bool empty(int a) const { return ptr[a] == ptr[a + 1]; }
  void add(int from, int to) {
    if (from >= to) return;
    start.push_back(from);
    stop.push_back(to);
  }
};

struct Variant {
  uint64_t group;
  double at, reach;
  int index;
  bool operator<(const Variant& b) const {
    return std::tie(group, at, reach, index) < std::tie(b.group, b.at, b.reach, b.index);
  }
};

struct Scratch {
  Runs runs;
  std::vector<Variant> sorted;
  std::vector<int> excluded, linked, before;
  std::vector<double> running, y, sums, ok, squares, near, w;
};

// Gene g's runs into w.runs; returns what is wrong with the kernel, or null.
const char* load_runs(const CovarData& d, const CovarKernel& kernel, int g, Scratch& w) {
  constexpr uint64_t kNone = UINT64_MAX;
  const int64_t off = d.gene_offset[g];
  const int n = static_cast<int>(d.gene_offset[g + 1] - off);
  const bool listed_only = kernel.listed_only[g];
  const double low = kernel.low[g];
  // Members by group and position, then the variants without a group.
  w.sorted.resize(n);
  for (int i = 0; i < n; ++i) {
    w.sorted[i] = {kNone, 0.0, 0.0, i};
    const int64_t v = off + i;
    if (listed_only || kernel.group[v] < 0) continue;
    const double at = kernel.position[v], high = kernel.high[v];
    if (!kernel.support[v]) return "has members outside its kernel group support";
    if (!std::isfinite(at)) return "must have finite positions";
    if (!(0 <= low && low <= high)) return "must have 0 <= low <= high";
    w.sorted[i] = {static_cast<uint64_t>(kernel.group[v]), at, at + high, i};
  }
  const std::vector<Variant>& sorted = w.sorted;
  if (!std::is_sorted(sorted.begin(), sorted.end())) std::sort(w.sorted.begin(), w.sorted.end());
  Runs& k = w.runs;
  k.order.resize(n);
  k.rank.resize(n);
  k.ptr.assign(1, 0);
  k.start.clear();
  k.stop.clear();
  for (int a = 0; a < n; ++a) k.rank[k.order[a] = sorted[a].index] = a;
  for (int first = 0, end; first < n; first = end) {
    const uint64_t group = sorted[first].group;
    for (end = first; end < n && sorted[end].group == group;) ++end;
    // Along a group every bound moves forward with the member: [l0, l1) of the
    // partners before it and [r0, r1) of those after it.
    int l0 = first, l1 = first, r0 = first, r1 = first;
    for (int a = first; a < end; ++a) {
      const Variant& v = sorted[a];
      if (group != kNone) {
        if (a > first && v.reach < sorted[a - 1].reach)
          return "must not have position + high decrease with position in a group";
        while (l0 < a && sorted[l0].reach <= v.at) ++l0;
        while (l1 < a && sorted[l1].at + low <= v.at) ++l1;
        r0 = std::max(r0, a + 1);
        while (r0 < end && sorted[r0].at < v.at + low) ++r0;
        while (r1 < end && sorted[r1].at < v.reach) ++r1;
      }
      const int64_t from = kernel.listed_ptr[off + v.index], to = kernel.listed_ptr[off + v.index + 1];
      if (listed_only) {
        for (int64_t t = from; t < to; ++t) k.add(kernel.listed_start[t], kernel.listed_stop[t]);
      } else if (from == to) {
        k.add(l0, l1);
        k.add(r0, r1);
      } else {
        w.excluded.clear();
        for (int64_t t = from; t < to; ++t)
          for (int j = kernel.listed_start[t]; j < kernel.listed_stop[t]; ++j)
            w.excluded.push_back(k.rank[j]);
        std::sort(w.excluded.begin(), w.excluded.end());
        // The two runs, cut at the excluded partners.
        auto next = w.excluded.begin();
        for (auto [start, stop] : {std::pair(l0, l1), std::pair(r0, r1)}) {
          for (; next != w.excluded.end() && *next < stop; ++next) {
            if (*next < start) return "excludes pairs that it does not have";
            k.add(start, *next);
            start = *next + 1;
          }
          k.add(start, stop);
        }
        if (next != w.excluded.end()) return "excludes pairs that it does not have";
      }
      k.ptr.push_back(static_cast<int>(k.start.size()));
    }
  }
  return nullptr;
}

// tr(K S K S) and each variant's (S K S)_vv and (K S)_vv for S = D S D =
// diag(delta) + O. As K is zero on the diagonal, tr(K S K S) is
//   delta'K delta + 2 sum_yz O_yz (K diag(delta) K)_yz + tr(O K O K),
// with the first term left to the caller. O holds few entries, all between
// linked variants, so O K is formed between those alone.
double ld_terms(const GeneInputs& in, Scratch& w) {
  const Runs& k = w.runs;
  const int n = in.n, delta = in.width - 2;
  w.squares.assign(n, 0.0);
  w.near.assign(n, 0.0);
  // The linked variants in the kernel's order, and how many precede each rank.
  w.linked.clear();
  w.before.resize(n + 1);
  for (int a = 0; a < n; ++a) {
    w.before[a] = static_cast<int>(w.linked.size());
    if (in.linked[k.order[a]]) w.linked.push_back(a);
  }
  const int m = w.before[n] = static_cast<int>(w.linked.size());
  auto place = [&](int variant) { return w.before[k.rank[variant]]; };
  // Each row of O K, from running sums of O's row along the kernel's order.
  const std::size_t stride = m;
  w.ok.resize(stride * stride);
  auto ok = [&](int p) { return w.ok.data() + p * stride; };
  for (int p = 0; p < m; ++p) {
    const int v = k.order[w.linked[p]];
    w.sums.assign(stride + 1, 0.0);
    for (int t = in.row_ptr[v]; t < in.row_ptr[v + 1]; ++t)
      if (in.col[t] != v) w.sums[place(in.col[t]) + 1] = in.val[t];
    std::partial_sum(w.sums.begin(), w.sums.end(), w.sums.begin());
    for (int q = 0; q < m; ++q) {
      double sum = 0.0;
      for (int t = k.ptr[w.linked[q]]; t < k.ptr[w.linked[q] + 1]; ++t)
        sum += w.sums[w.before[k.stop[t]]] - w.sums[w.before[k.start[t]]];
      ok(p)[q] = sum;
    }
  }
  // The sum of delta over the partners that ranks a and b share.
  auto shared = [&](int a, int b) {
    double total = 0.0;
    for (int s = k.ptr[a], t = k.ptr[b]; s < k.ptr[a + 1] && t < k.ptr[b + 1];) {
      const std::size_t from = std::max(k.start[s], k.start[t]), to = std::min(k.stop[s], k.stop[t]);
      if (from < to) total += w.running[to * in.width + delta] - w.running[from * in.width + delta];
      k.stop[s] < k.stop[t] ? ++s : ++t;
    }
    return total;
  };
  double total = 0.0;
  for (int p = 0; p < m; ++p) {
    const int a = w.linked[p], v = k.order[a];
    for (int q = 0; q < p; ++q) total += 2.0 * ok(p)[q] * ok(q)[p];
    total += ok(p)[p] * ok(p)[p];
    w.near[v] = ok(p)[p];
    w.squares[v] = 2.0 * in.x[static_cast<std::size_t>(v) * in.width + delta] * ok(p)[p];
    for (int t = in.row_ptr[v]; t < in.row_ptr[v + 1]; ++t) {
      if (in.col[t] == v) continue;
      w.squares[v] += in.val[t] * ok(p)[place(in.col[t])];
      total += 2.0 * in.val[t] * shared(a, k.rank[in.col[t]]);
    }
  }
  return total;
}

const char* kernel_moments(const CovarData& d, const CovarKernel& kernel, int g, GeneInputs& in,
                           bool& ready, Scratch& w) {
  const int64_t off = d.gene_offset[g];
  const int n = in.n, B = d.n_burden, nd = d.n_diag, nb = d.n_base;
  const int added = kernel.with_indep ? 2 : 1, width = nb + added, last = added - 1;
  double* pair = kernel.pair_trace + static_cast<std::size_t>(g) * added * width;
  double* covar = pair + static_cast<std::size_t>(last) * width;
  double* trace = kernel.trace + static_cast<std::size_t>(g) * added;
  double* quad = kernel.quadform + static_cast<std::size_t>(g) * added;
  double* numer = kernel.numerator + static_cast<std::size_t>(g) * width;
  double* denom = kernel.denominator + static_cast<std::size_t>(g) * width;
  std::fill(pair, pair + added * width, 0.0);
  std::fill(trace, trace + added, 0.0);
  std::fill(quad, quad + added, 0.0);
  std::fill(numer, numer + width, 0.0);
  std::fill(denom, denom + width, 0.0);
  kernel.pair_counts[g] = 0;
  kernel.eligible[g] = false;
  if (const char* problem = load_runs(d, kernel, g, w)) return problem;
  const Runs& k = w.runs;
  if (k.start.empty()) return nullptr;
  kernel.eligible[g] = true;
  if (!ready) prepare(d, g, off, in);
  ready = true;

  // y = K x, from running sums of x along the kernel's order.
  const int nx = in.width, M = 2 * B, BETA = M + 1, DELTA = M + 2, ONE = M + 3;
  const std::size_t stride = nx;
  auto x = [&](int i) { return in.x.data() + i * stride; };
  auto y = [&](int i) { return w.y.data() + i * stride; };
  w.running.assign((n + 1) * stride, 0.0);
  w.y.assign(n * stride, 0.0);
  for (int a = 0; a < n; ++a) {
    const double *from = w.running.data() + a * stride, *row = x(k.order[a]);
    double* to = w.running.data() + (a + 1) * stride;
    for (int c = 0; c < nx; ++c) to[c] = from[c] + row[c];
  }
  for (int a = 0; a < n; ++a) {
    double* out = y(k.order[a]);
    for (int t = k.ptr[a]; t < k.ptr[a + 1]; ++t) {
      // A run of one variant is its row, without the running sums' rounding.
      const bool one = k.stop[t] == k.start[t] + 1;
      const double* to = w.running.data() + k.stop[t] * stride;
      const double* from = w.running.data() + k.start[t] * stride;
      const double* row = x(k.order[k.start[t]]);
      for (int c = 0; c < nx; ++c) out[c] += one ? row[c] : to[c] - from[c];
    }
  }

  // The burden and cross forms sum_i f_i a_il b_ir, twice for cross pairs.
  const int nc = static_cast<int>(d.cross_index.size());
  auto add_forms = [&](double f, const double* a, const double* b, double* out) {
    for (int c = 0; c < B; ++c) out[d.burden_index[c]] += f * a[c] * b[c];
    for (int c = 0; c < nc; ++c) {
      const int l = d.cross_left[c], r = d.cross_right[c];
      out[d.cross_index[c]] += f * (a[l] * b[r] + a[r] * b[l]);
    }
  };
  double mkm = 0.0, ordered = 0.0, self = 0.0, sandwich = 0.0;
  for (int a = 0; a < n; ++a) {
    if (k.empty(a)) continue;
    const double *xi = x(k.order[a]), *yi = y(k.order[a]);
    add_forms(1.0, xi, yi, covar);
    add_forms(1.0, xi + B, yi + B, numer);
    add_forms(yi[ONE], xi + B, xi + B, denom);
    mkm += xi[M] * yi[M];
    quad[last] += xi[BETA] * yi[BETA];
    self += xi[DELTA] * yi[DELTA];
    ordered += yi[ONE];
  }
  kernel.pair_counts[g] = static_cast<int64_t>(ordered / 2.0 + 0.5);
  self += ld_terms(in, w);
  // w_v = (R K R)_vv = (S K S)_vv - 2 m_v (S K m)_v + m_v^2 m'K m.
  w.w.resize(n);
  for (int v = 0; v < n; ++v) {
    double skm = 0.0;
    for (int t = in.row_ptr[v]; t < in.row_ptr[v + 1]; ++t) skm += in.val[t] * y(in.col[t])[M];
    sandwich += y(v)[M] * skm;
    const double m = in.mean[v];
    w.w[v] = w.squares[v] - 2.0 * m * skm + m * m * mkm;
    trace[last] += w.near[v];
  }
  trace[last] -= mkm;
  covar[width - 1] = self - 2.0 * sandwich + mkm * mkm;
  auto diag = [&](int c) { return d.diag + static_cast<std::size_t>(c) * d.n_rows + off; };
  for (int c = 0; c < nd; ++c) covar[d.diag_index[c]] = std::inner_product(w.w.begin(), w.w.end(), diag(c), 0.0);
  for (std::size_t q = 0; q < d.independent_index.size(); ++q)
    for (int i = 0; i < n; ++i)
      denom[d.independent_index[q]] += y(i)[ONE] * diag(d.independent_column[q])[i];
  numer[width - 1] = ordered;
  if (kernel.with_indep) denom[nb] = ordered;
  for (int c = 0; c < width; ++c) {
    numer[c] /= ordered;
    denom[c] /= ordered;
  }
  if (!kernel.with_indep) return nullptr;

  // The diagonal kernel of the variants K pairs: sum_uv c_u R_uv^2 x_v for x
  // each diagonal column and c itself.
  auto paired = [&](int i) { return y(i)[ONE] > 0.0; };
  double mean2 = 0.0;
  for (int i = 0; i < n; ++i)
    if (paired(i)) mean2 += in.mean[i] * in.mean[i];
  for (int v = 0; v < n; ++v) {
    const double m = in.mean[v];
    double weight = m * m * mean2;
    for (int t = in.row_ptr[v]; t < in.row_ptr[v + 1]; ++t) {
      const int u = in.col[t];
      if (paired(u)) weight += in.val[t] * (in.val[t] - 2.0 * m * in.mean[u]);
    }
    for (int c = 0; c < nd; ++c) pair[d.diag_index[c]] += weight * diag(c)[v];
    if (!paired(v)) continue;
    pair[nb] += weight;
    pair[nb + 1] += w.w[v];
    trace[0] += x(v)[DELTA] - m * m;
    quad[0] += x(v)[BETA] * x(v)[BETA];
    add_forms(1.0, x(v), x(v), pair);
  }
  covar[nb] = pair[nb + 1];
  return nullptr;
}

}  // namespace

CovarProblem covar_moments(const CovarData& d) {
  GeneInputs in;
  Scratch scratch;
  for (int g = 0; g < d.n_genes; ++g) {
    in.n = static_cast<int>(d.gene_offset[g + 1] - d.gene_offset[g]);
    bool ready = false;
    for (std::size_t k = 0; k < d.kernels.size(); ++k)
      if (const char* problem = kernel_moments(d, d.kernels[k], g, in, ready, scratch))
        return {k, g, problem};
  }
  return {};
}

}  // namespace kasm
