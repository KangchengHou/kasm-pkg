#include "covar.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <tuple>
#include <utility>

namespace kasm {
namespace {

// Rows of a matrix with few nonzero columns: row i's at [ptr[i], ptr[i + 1]).
struct SparseRows {
  std::vector<int> ptr, col;
  std::vector<double> val;
  void clear() {
    ptr.assign(1, 0);
    col.clear();
    val.clear();
  }
  void add_row(const double* row, int width) {
    for (int c = 0; c < width; ++c)
      if (row[c] != 0.0) {
        col.push_back(c);
        val.push_back(row[c]);
      }
    ptr.push_back(static_cast<int>(col.size()));
  }
};

// One gene's inputs that every kernel shares: its aligned LD R = S - m m' as
// S = D S D's sparse rows and the scaled mean m, m'U, and the rows
// x = [U, 0, S U, m, beta, diag(S), 1], where [U, 0] and [S U, m] have few
// nonzero entries, burden and spread, and give U and R U = S U - m (m'U).
// For the diagonal columns c, by_diag holds the rows [(R o R) c, S (m o c), c]
// and mean_square the sums of m_v^2 c_v.
struct GeneInputs {
  int n = 0, width = 0;
  std::vector<int> inv, row_ptr, col, linked;  // linked: with LD off the diagonal
  std::vector<double> val, mean, mean_burden, x, by_diag, mean_square;
  SparseRows burden, spread;
};

void prepare(const CovarData& d, int g, int64_t off, GeneInputs& in) {
  const int n = in.n, B = d.n_burden, nd = d.n_diag, M = 2 * B + 1, width = in.width = M + 4;
  align_gene(d.panel, g, n, off, in.inv, in.row_ptr, in.col, in.val, in.mean);
  in.x.assign(static_cast<std::size_t>(n) * width, 0.0);
  in.by_diag.assign(static_cast<std::size_t>(n) * 3 * nd, 0.0);
  in.linked.clear();
  in.burden.clear();
  in.spread.clear();
  in.mean_burden.assign(B, 0.0);
  in.mean_square.assign(nd, 0.0);
  auto burden = [&](int i, int b) { return d.burden[static_cast<std::size_t>(b) * d.n_rows + off + i]; };
  auto diag = [&](int i, int c) { return d.diag[static_cast<std::size_t>(c) * d.n_rows + off + i]; };
  for (int i = 0; i < n; ++i) {
    for (int b = 0; b < B; ++b) in.mean_burden[b] += in.mean[i] * burden(i, b);
    for (int c = 0; c < nd; ++c) in.mean_square[c] += in.mean[i] * in.mean[i] * diag(i, c);
  }
  for (int i = 0; i < n; ++i) {
    double* x = in.x.data() + static_cast<std::size_t>(i) * width;
    double* by_diag = in.by_diag.data() + static_cast<std::size_t>(i) * 3 * nd;
    const double m = in.mean[i];
    for (int b = 0; b < B; ++b) x[b] = burden(i, b);
    for (int t = in.row_ptr[i]; t < in.row_ptr[i + 1]; ++t) {
      const int j = in.col[t];
      const double ld = in.val[t];
      for (int b = 0; b < B; ++b) x[B + 1 + b] += ld * burden(j, b);
      for (int c = 0; c < nd; ++c) {
        by_diag[c] += ld * ld * diag(j, c);
        by_diag[nd + c] += ld * in.mean[j] * diag(j, c);
      }
      if (j == i)
        x[M + 2] += ld;
      else if (in.linked.empty() || in.linked.back() != i)
        in.linked.push_back(i);
    }
    for (int c = 0; c < nd; ++c) {
      by_diag[c] += m * (m * in.mean_square[c] - 2.0 * by_diag[nd + c]);
      by_diag[2 * nd + c] = diag(i, c);
    }
    x[M] = m;
    x[M + 1] = d.beta[off + i];
    x[M + 3] = 1.0;
    in.burden.add_row(x, B + 1);
    in.spread.add_row(x + B + 1, B + 1);
  }
}

// One gene's kernel: the variants that have partners in an order, and each
// rank's partners as runs [start, stop) of ranks, ascending. A variant
// without partners has rank -1.
struct Runs {
  std::vector<int> order, rank, ptr, start, stop;
  void clear(int n) {
    order.clear();
    rank.assign(n, -1);
    ptr.assign(1, 0);
    start.clear();
    stop.clear();
  }
  // Partners of the row that is not yet closed; a run may go on the last one.
  void add(int from, int to) {
    if (from >= to) return;
    if (static_cast<int>(stop.size()) > ptr.back() && stop.back() == from) {
      stop.back() = to;
      return;
    }
    start.push_back(from);
    stop.push_back(to);
  }
  void close_row() { ptr.push_back(static_cast<int>(start.size())); }
};

struct Variant {
  int64_t group;
  double at, reach;
  int index;
  bool operator<(const Variant& b) const {
    return std::tie(group, at, reach, index) < std::tie(b.group, b.at, b.reach, b.index);
  }
};

struct Scratch {
  Runs runs;
  std::vector<Variant> sorted;
  std::vector<int64_t> next;
  std::vector<int> excluded, before, filled;
  std::vector<double> running, y, sums, ok, squares, outer, by_diag;
};

// What is wrong with a gene's listed pairs, or null.
const char* check_listed(const CovarKernel& kernel, int64_t off, int n, Scratch& w) {
  const int64_t* ptr = kernel.listed_ptr + off;
  // Rows come in order, so with symmetric pairs each variant j is met in the
  // order of its own partners, of which next[j] is the first not met yet.
  w.next.assign(ptr, ptr + n);
  for (int i = 0; i < n; ++i) {
    for (int64_t t = ptr[i]; t < ptr[i + 1]; ++t) {
      const int64_t j = kernel.listed[t] - off;
      if (j == i) return "must have zero diagonal";
      if (j < 0 || j >= n) return "must pair variants of the same gene";
      if (w.next[j] == ptr[j + 1] || kernel.listed[w.next[j]++] != off + i) return "must be symmetric";
    }
    if (ptr[i] < ptr[i + 1] && !kernel.support[off + i])
      return "has entries outside its kernel group support";
  }
  return nullptr;
}

// The runs of a gene's groups and positions without the listed pairs; returns
// what is wrong with them, or null.
const char* window_runs(const CovarKernel& kernel, int64_t off, int n, Scratch& w) {
  constexpr const char* kNotPaired = "excludes pairs that it does not have";
  const double low = kernel.low;
  const int64_t* listed = kernel.listed_ptr + off;
  std::vector<Variant>& sorted = w.sorted;
  sorted.clear();
  for (int i = 0; i < n; ++i) {
    const int64_t v = off + i;
    if (kernel.group[v] < 0) {
      if (listed[i] < listed[i + 1]) return kNotPaired;
      continue;
    }
    const double at = kernel.position[v], high = kernel.high[v];
    if (!kernel.support[v]) return "has members outside its kernel group support";
    if (!std::isfinite(at)) return "must have finite positions";
    if (!(0 <= low && low <= high)) return "must have 0 <= low <= high";
    sorted.push_back({kernel.group[v], at, at + high, i});
  }
  if (!std::is_sorted(sorted.begin(), sorted.end())) std::sort(sorted.begin(), sorted.end());
  Runs& k = w.runs;
  const int members = static_cast<int>(sorted.size());
  for (int a = 0; a < members; ++a) k.rank[sorted[a].index] = a;
  // The ranks count all members at first, and before[a] those before a that
  // have partners.
  int m = 0;
  w.before.resize(members + 1);
  for (int first = 0, end; first < members; first = end) {
    for (end = first; end < members && sorted[end].group == sorted[first].group;) ++end;
    // Along a group every bound moves forward with the member: [l0, l1) of the
    // partners before it and [r0, r1) of those after it.
    int l0 = first, l1 = first, r0 = first, r1 = first;
    for (int a = first; a < end; ++a) {
      const Variant& v = sorted[a];
      if (a > first && v.reach < sorted[a - 1].reach)
        return "must not have position + high decrease with position in a group";
      while (l0 < a && sorted[l0].reach <= v.at) ++l0;
      while (l1 < a && sorted[l1].at + low <= v.at) ++l1;
      r0 = std::max(r0, a + 1);
      while (r0 < end && sorted[r0].at < v.at + low) ++r0;
      while (r1 < end && sorted[r1].at < v.reach) ++r1;
      w.excluded.clear();
      for (int64_t t = listed[v.index]; t < listed[v.index + 1]; ++t)
        w.excluded.push_back(k.rank[kernel.listed[t] - off]);
      std::sort(w.excluded.begin(), w.excluded.end());
      // The two runs, cut at the excluded partners.
      auto next = w.excluded.begin();
      for (auto [start, stop] : {std::pair(l0, l1), std::pair(r0, r1)}) {
        for (; next != w.excluded.end() && *next < stop; ++next) {
          if (*next < start) return kNotPaired;
          k.add(start, *next);
          start = *next + 1;
        }
        k.add(start, stop);
      }
      if (next != w.excluded.end()) return kNotPaired;
      w.before[a] = m;
      if (static_cast<int>(k.start.size()) == k.ptr.back()) continue;
      k.close_row();
      k.order.push_back(v.index);
      ++m;
    }
  }
  w.before[members] = m;
  for (const Variant& v : sorted) k.rank[v.index] = -1;
  for (int a = 0; a < m; ++a) k.rank[k.order[a]] = a;
  for (int& start : k.start) start = w.before[start];
  for (int& stop : k.stop) stop = w.before[stop];
  return nullptr;
}

// Gene g's runs into w.runs; returns what is wrong with the kernel, or null.
const char* load_runs(const CovarData& d, const CovarKernel& kernel, int g, Scratch& w) {
  const int64_t off = d.gene_offset[g];
  const int n = static_cast<int>(d.gene_offset[g + 1] - off);
  const int64_t* listed = kernel.listed_ptr + off;
  Runs& k = w.runs;
  k.clear(n);
  if (listed[0] < listed[n])
    if (const char* problem = check_listed(kernel, off, n, w)) return problem;
  if (!kernel.listed_only) return window_runs(kernel, off, n, w);
  for (int v = 0; v < n; ++v)
    if (listed[v] < listed[v + 1]) {
      k.rank[v] = static_cast<int>(k.order.size());
      k.order.push_back(v);
    }
  for (int v : k.order) {
    for (int64_t t = listed[v]; t < listed[v + 1]; ++t) {
      const int a = k.rank[kernel.listed[t] - off];
      k.add(a, a + 1);
    }
    k.close_row();
  }
  return nullptr;
}

// tr(K S K S), tr(S K) and, in w.squares, each variant's (S K S)_vv for
// S = D S D = diag(delta) + O. As K is zero on the diagonal, tr(K S K S) is
//   delta'K delta + 2 sum_yz O_yz (K diag(delta) K)_yz + tr(O K O K),
// with the first term left to the caller. O holds few entries, all between
// linked variants, so O K is formed between those alone.
std::pair<double, double> ld_terms(const GeneInputs& in, Scratch& w) {
  const Runs& k = w.runs;
  const int delta = in.width - 2;
  // How many linked variants precede each rank.
  w.before.assign(k.order.size() + 1, 0);
  for (int v : in.linked)
    if (k.rank[v] >= 0) w.before[k.rank[v] + 1] = 1;
  std::partial_sum(w.before.begin(), w.before.end(), w.before.begin());
  const std::size_t m = w.before.back();
  // Calls f with the rank of each variant with a partner that v is in LD with,
  // and the LD.
  auto each_link = [&](int v, auto f) {
    for (int t = in.row_ptr[v]; t < in.row_ptr[v + 1]; ++t)
      if (in.col[t] != v && k.rank[in.col[t]] >= 0) f(k.rank[in.col[t]], in.val[t]);
  };
  // The sum of delta over the partners that ranks a and b share.
  auto shared = [&](int a, int b) {
    double sum = 0.0;
    for (int s = k.ptr[a], t = k.ptr[b]; s < k.ptr[a + 1] && t < k.ptr[b + 1];) {
      const std::size_t from = std::max(k.start[s], k.start[t]), to = std::min(k.stop[s], k.stop[t]);
      if (from < to) sum += w.running[to * in.width + delta] - w.running[from * in.width + delta];
      k.stop[s] < k.stop[t] ? ++s : ++t;
    }
    return sum;
  };
  w.squares.assign(in.n, 0.0);
  w.filled.clear();
  w.ok.clear();
  double total = 0.0, trace = 0.0;
  bool any = true;
  for (int v : in.linked) {
    // v's row of O K adds up K's rows of its links: a run adds the LD where it
    // starts and takes it off where it stops, for a running sum.
    if (any) w.sums.assign(m + 1, 0.0);
    any = false;
    const int a = k.rank[v];
    each_link(v, [&](int b, double ld) {
      if (a >= 0) total += 2.0 * ld * shared(a, b);
      for (int t = k.ptr[b]; t < k.ptr[b + 1]; ++t) {
        const int start = w.before[k.start[t]], stop = w.before[k.stop[t]];
        if (start == stop) continue;
        any = true;
        w.sums[start] += ld;
        w.sums[stop] -= ld;
      }
    });
    if (!any) continue;
    std::partial_sum(w.sums.begin(), w.sums.end(), w.sums.begin());
    each_link(v, [&](int b, double ld) { w.squares[v] += ld * w.sums[w.before[b]]; });
    if (a < 0) continue;
    const double own = w.sums[w.before[a]];
    trace += own;
    total += own * own;
    w.squares[v] += 2.0 * in.x[static_cast<std::size_t>(v) * in.width + delta] * own;
    w.filled.push_back(w.before[a]);
    w.ok.insert(w.ok.end(), w.sums.begin(), w.sums.end() - 1);
  }
  for (std::size_t p = 0; p < w.filled.size(); ++p)
    for (std::size_t q = 0; q < p; ++q)
      total += 2.0 * w.ok[p * m + w.filled[q]] * w.ok[q * m + w.filled[p]];
  return {total, trace};
}

const char* kernel_moments(const CovarData& d, const CovarKernel& kernel, int g, GeneInputs& in,
                           bool& ready, Scratch& w) {
  const int64_t off = d.gene_offset[g];
  const int B = d.n_burden, nd = d.n_diag, nb = d.n_base;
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

  // y = K x by rank, from running sums of x along the kernel's order.
  const int n = static_cast<int>(k.order.size());
  const int nx = in.width, N = B + 1, M = 2 * B + 1, BETA = M + 1, DELTA = M + 2, ONE = M + 3;
  const std::size_t stride = nx;
  auto x = [&](int i) { return in.x.data() + i * stride; };
  auto y = [&](int a) { return w.y.data() + a * stride; };
  w.running.resize((n + 1) * stride);
  std::fill(w.running.begin(), w.running.begin() + stride, 0.0);
  w.y.assign(n * stride, 0.0);
  for (int a = 0; a < n; ++a) {
    const double *from = w.running.data() + a * stride, *row = x(k.order[a]);
    double* to = w.running.data() + (a + 1) * stride;
    for (int c = 0; c < nx; ++c) to[c] = from[c] + row[c];
  }
  for (int a = 0; a < n; ++a) {
    double* out = y(a);
    for (int t = k.ptr[a]; t < k.ptr[a + 1]; ++t) {
      // A run of one variant is its row, without the running sums' rounding.
      const bool one = k.stop[t] == k.start[t] + 1;
      const double* to = w.running.data() + k.stop[t] * stride;
      const double* from = w.running.data() + k.start[t] * stride;
      const double* row = x(k.order[k.start[t]]);
      for (int c = 0; c < nx; ++c) out[c] += one ? row[c] : to[c] - from[c];
    }
  }

  // N x N sums over variants of f times a row of [U, 0] or [S U, m] by a row of
  // K times it, or by itself, and the burden and cross forms of such a sum,
  // where the last column takes m'U off.
  auto outer = [&](int which) { return w.outer.data() + static_cast<std::size_t>(which) * N * N; };
  auto add_outer = [&](const SparseRows& rows, int v, const double* b, double* sum) {
    for (int s = rows.ptr[v]; s < rows.ptr[v + 1]; ++s) {
      const double value = rows.val[s];
      double* to = sum + rows.col[s] * N;
      for (int r = 0; r < N; ++r) to[r] += value * b[r];
    }
  };
  auto add_square = [&](const SparseRows& rows, int v, double f, double* sum) {
    for (int s = rows.ptr[v]; s < rows.ptr[v + 1]; ++s)
      for (int t = rows.ptr[v]; t < rows.ptr[v + 1]; ++t)
        sum[rows.col[s] * N + rows.col[t]] += f * rows.val[s] * rows.val[t];
  };
  auto take_forms = [&](double* sum, double* out) {
    const double* mu = in.mean_burden.data();
    for (int l = 0; l < B; ++l)
      for (int r = 0; r < N; ++r) sum[l * N + r] -= mu[l] * sum[B * N + r];
    auto form = [&](int l, int r) { return sum[l * N + r] - mu[r] * sum[l * N + B]; };
    for (int c = 0; c < B; ++c) out[d.burden_index[c]] = form(c, c);
    for (std::size_t c = 0; c < d.cross_index.size(); ++c)
      out[d.cross_index[c]] = form(d.cross_left[c], d.cross_right[c]) + form(d.cross_right[c], d.cross_left[c]);
  };
  w.outer.assign(static_cast<std::size_t>(4) * N * N, 0.0);
  double mkm = 0.0, ordered = 0.0, self = 0.0, sandwich = 0.0, mean2 = 0.0;
  for (int a = 0; a < n; ++a) {
    const int v = k.order[a];
    const double *xi = x(v), *yi = y(a);
    add_outer(in.spread, v, yi + N, outer(0));
    add_outer(in.burden, v, yi, outer(1));
    add_square(in.burden, v, yi[ONE], outer(2));
    mkm += xi[M] * yi[M];
    mean2 += xi[M] * xi[M];
    quad[last] += xi[BETA] * yi[BETA];
    self += xi[DELTA] * yi[DELTA];
    ordered += yi[ONE];
  }
  kernel.pair_counts[g] = static_cast<int64_t>(ordered / 2.0 + 0.5);
  const auto [linked_self, linked_trace] = ld_terms(in, w);
  self += linked_self;
  trace[last] = linked_trace - mkm;
  // covar takes c'w for the diagonal columns c and w_v = (R K R)_vv =
  // (S K S)_vv - 2 m_v (S K m)_v + m_v^2 m'K m. The diagonal kernel of the
  // variants K pairs takes the sums over those variants of (R o R) c and w.
  w.by_diag.assign(static_cast<std::size_t>(3) * nd, 0.0);
  double* by_diag = w.by_diag.data();
  auto add_diag = [&](int v, int which, double f, double* sum) {
    const double* row = in.by_diag.data() + (static_cast<std::size_t>(v) * 3 + which) * nd;
    for (int c = 0; c < nd; ++c) sum[c] += f * row[c];
  };
  for (int v : in.linked) add_diag(v, 2, w.squares[v], by_diag + nd);
  for (int a = 0; a < n; ++a) {
    const int v = k.order[a];
    const double *xi = x(v), *yi = y(a);
    const double m = xi[M];
    double skm = 0.0, weight = m * m * mean2;
    for (int t = in.row_ptr[v]; t < in.row_ptr[v + 1]; ++t) {
      const int u = in.col[t];
      if (k.rank[u] < 0) continue;
      skm += in.val[t] * y(k.rank[u])[M];
      weight += in.val[t] * (in.val[t] - 2.0 * m * in.mean[u]);
    }
    sandwich += yi[M] * skm;
    add_diag(v, 1, -2.0 * yi[M], by_diag + nd);
    add_diag(v, 2, yi[ONE], by_diag + 2 * nd);
    if (!kernel.with_indep) continue;
    add_diag(v, 0, 1.0, by_diag);
    add_square(in.spread, v, 1.0, outer(3));
    pair[nb] += weight;
    pair[nb + 1] += w.squares[v] - 2.0 * m * skm + m * m * mkm;
    trace[0] += xi[DELTA] - m * m;
    quad[0] += xi[BETA] * xi[BETA];
  }
  for (int c = 0; c < nd; ++c) {
    pair[d.diag_index[c]] = by_diag[c];
    covar[d.diag_index[c]] = by_diag[nd + c] + in.mean_square[c] * mkm;
  }
  for (std::size_t q = 0; q < d.independent_index.size(); ++q)
    denom[d.independent_index[q]] = by_diag[2 * nd + d.independent_column[q]];
  take_forms(outer(0), covar);
  take_forms(outer(1), numer);
  take_forms(outer(2), denom);
  covar[width - 1] = self - 2.0 * sandwich + mkm * mkm;
  numer[width - 1] = ordered;
  if (kernel.with_indep) {
    take_forms(outer(3), pair);
    denom[nb] = ordered;
    covar[nb] = pair[nb + 1];
  }
  for (int c = 0; c < width; ++c) {
    numer[c] /= ordered;
    denom[c] /= ordered;
  }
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
