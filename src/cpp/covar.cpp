#include "covar.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace kasm {
namespace {

// A partition of some of a gene's variants, code -1 for none, and the
// kernel C = A A' - diag(x) pairing every two members of a group, for A the
// members' group indicators and x their sum. Y = S A holds each row's LD
// summed by group, as sparse rows, and Z = O A the same for O the LD off
// the diagonal, so that Y_v = S_vv A_v + Z_v.
struct Grouping {
  const int32_t* code = nullptr;
  int n_groups = 0;
  std::vector<int> count, first, cursor, order, y_ptr, y_group, z_ptr, z_group, touched;
  std::vector<double> y_val, z_val, buffer, sums;
  std::vector<char> mark;

  bool member(int i) const { return code[i] >= 0; }
};

// Rows of a matrix with few nonzero columns: row a's nonzero entries at
// [ptr[a], ptr[a + 1]), and, where a window keeps them, the running sums
// of every column, the first a rows' at a.
struct SparseRows {
  std::vector<int> ptr, col;
  std::vector<double> val, hi, lo;
};

// One gene's inputs that every kernel shares, built when the first kernel
// with pairs in the gene needs them: its aligned LD (row_ptr, col, val), the
// LD's diagonal delta, whether each row has LD off the diagonal (linked),
// those rows in order (links) and each row's place among them (link_id, -1
// for none),
// the scaled mean md, the designs U and W variant-major, m'U,
// sum_v W_vk m_v^2, P0 = (D S D) U and U as sparse rows, so that
// P = R U = P0 - m (m'U), and, a row at a time as kernels reach them,
// Q = (D S D)(W o m).
struct GeneInputs {
  int n = 0;
  int64_t off = 0;
  bool ready = false;
  std::vector<int> inv, row_ptr, col, links, link_id;
  std::vector<double> val, delta, md, U, W, aU, wmd2, Q;
  std::vector<char> linked, has_q;
  SparseRows p0, u;
};

// hi + lo += x, keeping hi + lo exact as a sum of two doubles can.
inline void add_exact(double& hi, double& lo, double x) {
  const double sum = hi + x, back = sum - hi;
  lo += (hi - (sum - back)) + (x - back);
  hi = sum;
}

// A gene's LD off the diagonal in a window's member columns: each linked
// row's entries, the k-th linked row's at [ptr[k], ptr[k + 1]), sorted by
// their columns' ranks, and the row's running sums as hi + lo, the first j
// entries of row k at k + ptr[k] + j, so that a row's sum over a range of
// ranks costs two searches and keeps its precision.
struct WindowRows {
  std::vector<int> ptr, rank;
  std::vector<double> value, hi, lo;
  std::vector<std::pair<int, double>> row;

  // Linked row k's sum over the members of ranks [from, to).
  double sum(int k, int from, int to) const {
    if (from >= to || ptr[k] == ptr[k + 1]) return 0.0;
    const int* first = rank.data() + ptr[k];
    const int* last = rank.data() + ptr[k + 1];
    const int* a = std::lower_bound(first, last, from);
    const int* b = std::lower_bound(a, last, to);
    const std::size_t i = static_cast<std::size_t>(a - rank.data()) + k,
                      j = static_cast<std::size_t>(b - rank.data()) + k;
    return (hi[j] - hi[i]) + (lo[j] - lo[i]);
  }
};

// A window kernel's members in one gene, in the kernel's order (by group,
// position and reach), with their positions, starts and reaches, each
// variant's rank in that order (-1 off the members), and each member's
// pairs as the ranges [l0, l1) before it and [r0, r1) after it in that
// order; every range end is nondecreasing in rank. Running sums along the
// order are kept as hi + lo pairs, so that a range's sum keeps its
// precision however large the running sum grows.
struct Window {
  int m = 0;
  std::vector<int> member, rank, group, l0, l1, r0, r1;
  std::vector<double> position, start, reach, wm, right;
  std::vector<double> tree_hi, tree_lo, block_hi, block_lo;
  // What depends on the members' order alone, for the gene `summed` and the
  // order `summed_member`, which the next kernel with the same order
  // reuses: running sums of m, beta and delta (hi, lo); P0 = (D S D) U and
  // U as sparse rows; the LD between members; and the ranks of the members
  // with any (rows).
  int summed = -1;
  std::vector<int> summed_member, rows;
  std::vector<double> hi, lo;
  SparseRows p0, u;
  WindowRows ld;
};

// Per-kernel scratch; KP, KU, ks and kd stay zero outside the kernel in use,
// and KP holds K P0.
// partners lists each burden column l's crosses c, with the other column
// r, at [partner_ptr[l], partner_ptr[l + 1]); cross_of[l * B + r] is the
// cross of columns l and r in either order, or -1; and need holds, in
// words of `words` bits each, the set of l and its crosses' other columns.
struct Scratch {
  std::vector<int> partner_ptr, partner_cross, partner_col, cross_of;
  int words = 0;
  std::vector<uint64_t> need, mask;
  std::vector<int> active, sparse_rows, near;
  std::vector<int64_t> degree;
  std::vector<double> KP, KU, kmu, Ak, dpw, ks, kd, member, diag_sums, forms, z, row;
  std::vector<char> near_mark;
  Grouping outer, inner;
  Window window;
};

// Rows [off, off + n) of a column-major (columns x n_rows) array, variant-major.
void gather(const double* source, int columns, int64_t n_rows, int n, int64_t off,
            std::vector<double>& out) {
  out.resize(static_cast<std::size_t>(n) * columns);
  for (int c = 0; c < columns; ++c) {
    const double* column = source + static_cast<std::size_t>(c) * n_rows + off;
    for (int i = 0; i < n; ++i) out[static_cast<std::size_t>(i) * columns + c] = column[i];
  }
}

// Appends x's nonzero columns as the next row of a sparse rows' list.
inline void sparse_row(SparseRows& rows, int width, const double* x) {
  for (int c = 0; c < width; ++c)
    if (x[c] != 0.0) {
      rows.col.push_back(c);
      rows.val.push_back(x[c]);
    }
  rows.ptr.push_back(static_cast<int>(rows.col.size()));
}

// f x_i y_i' summed into the burden and cross forms, for x_i a sparse row
// and y_i dense: the diagonal f x_il y_il and, for each cross (l, r),
// f x_il y_ir here and f x_ir y_il from r's own entry. Over the rows, with
// y = K x for a symmetric K, these give x_l'K x_l and 2 x_l'K x_r.
inline void add_forms(const Scratch& w, int B, const SparseRows& x, int i, const double* y,
                      double f, double* form) {
  for (int t = x.ptr[i]; t < x.ptr[i + 1]; ++t) {
    const int l = x.col[t];
    const double v = f * x.val[t];
    form[l] += v * y[l];
    for (int s = w.partner_ptr[l]; s < w.partner_ptr[l + 1]; ++s)
      form[B + w.partner_cross[s]] += v * y[w.partner_col[s]];
  }
}

// f x_i x_i' summed into the burden and cross forms: f x_il^2 and
// 2 f x_il x_ir.
inline void add_square_forms(const Scratch& w, int B, const SparseRows& x, int i, double f,
                             double* form) {
  for (int t = x.ptr[i]; t < x.ptr[i + 1]; ++t) {
    const int l = x.col[t];
    const double v = f * x.val[t];
    form[l] += v * x.val[t];
    for (int s = t + 1; s < x.ptr[i + 1]; ++s) {
      const int c = w.cross_of[static_cast<std::size_t>(l) * B + x.col[s]];
      if (c >= 0) form[B + c] += 2.0 * v * x.val[s];
    }
  }
}

// With P = P0 - m aU' for aU = U'm, a form P'K P from P0'K P0, z = P0'K m
// and m'K m: P'K P = P0'K P0 - aU z' - z aU' + (m'K m) aU aU'.
inline void add_rank_one(const CovarData& d, const std::vector<double>& aU, const double* z,
                         double mkm, double* form) {
  const int B = d.n_burden, nc = static_cast<int>(d.cross_index.size());
  for (int b = 0; b < B; ++b) form[b] += aU[b] * (aU[b] * mkm - 2.0 * z[b]);
  for (int c = 0; c < nc; ++c) {
    const int l = d.cross_left[c], r = d.cross_right[c];
    form[B + c] += 2.0 * (aU[l] * (aU[r] * mkm - z[r]) - aU[r] * z[l]);
  }
}

void prepare(const CovarData& d, int g, GeneInputs& in, Scratch& w) {
  if (in.ready) return;
  in.ready = true;
  const int n = in.n, B = d.n_burden;
  align_gene(d.panel, g, n, in.off, in.inv, in.row_ptr, in.col, in.val, in.md);
  in.delta.assign(n, 0.0);
  in.linked.assign(n, 0);
  in.links.clear();
  in.link_id.assign(n, -1);
  for (int i = 0; i < n; ++i) {
    for (int t = in.row_ptr[i]; t < in.row_ptr[i + 1]; ++t) {
      if (in.col[t] == i)
        in.delta[i] += in.val[t];
      else
        in.linked[i] = 1;
    }
    if (in.linked[i]) {
      in.link_id[i] = static_cast<int>(in.links.size());
      in.links.push_back(i);
    }
  }
  gather(d.burden, B, d.n_rows, n, in.off, in.U);
  gather(d.diag, d.n_diag, d.n_rows, n, in.off, in.W);
  in.aU.assign(B, 0.0);
  for (int i = 0; i < n; ++i)
    for (int b = 0; b < B; ++b) in.aU[b] += in.md[i] * in.U[static_cast<std::size_t>(i) * B + b];
  const int nd = d.n_diag;
  in.wmd2.assign(nd, 0.0);
  for (int v = 0; v < n; ++v)
    for (int k = 0; k < nd; ++k)
      in.wmd2[k] += in.W[static_cast<std::size_t>(v) * nd + k] * in.md[v] * in.md[v];
  for (SparseRows* rows : {&in.p0, &in.u}) {
    rows->ptr.assign(1, 0);
    rows->col.clear();
    rows->val.clear();
  }
  w.row.resize(B);
  double* p0 = w.row.data();
  for (int i = 0; i < n; ++i) {
    std::fill(p0, p0 + B, 0.0);
    for (int t = in.row_ptr[i]; t < in.row_ptr[i + 1]; ++t) {
      const double* u = in.U.data() + static_cast<std::size_t>(in.col[t]) * B;
      for (int b = 0; b < B; ++b) p0[b] += in.val[t] * u[b];
    }
    sparse_row(in.p0, B, p0);
    sparse_row(in.u, B, in.U.data() + static_cast<std::size_t>(i) * B);
  }
  in.Q.resize(static_cast<std::size_t>(n) * nd);
  in.has_q.assign(n, 0);
  w.KP.assign(static_cast<std::size_t>(n) * B, 0.0);
  w.KU.assign(static_cast<std::size_t>(n) * B, 0.0);
}

// Row i of Q = (D S D)(W o m): sum_v (D S D)_iv W_vk m_v.
const double* q_row(const CovarData& d, GeneInputs& in, int i) {
  const int nd = d.n_diag;
  double* q = in.Q.data() + static_cast<std::size_t>(i) * nd;
  if (in.has_q[i]) return q;
  in.has_q[i] = 1;
  std::fill(q, q + nd, 0.0);
  for (int t = in.row_ptr[i]; t < in.row_ptr[i + 1]; ++t) {
    const int v = in.col[t];
    const double a = in.val[t] * in.md[v];
    const double* wv = in.W.data() + static_cast<std::size_t>(v) * nd;
    for (int k = 0; k < nd; ++k) q[k] += a * wv[k];
  }
  return q;
}

void count_groups(Grouping& p, const int32_t* code, int n) {
  p.code = code;
  p.n_groups = 0;
  for (int i = 0; i < n; ++i) p.n_groups = std::max(p.n_groups, code[i] + 1);
  p.count.assign(p.n_groups, 0);
  for (int i = 0; i < n; ++i)
    if (code[i] >= 0) ++p.count[code[i]];
}

// The members in group order, Y = S A and Z = O A, once the gene's LD is
// aligned.
void group_rows(Grouping& p, int n, const GeneInputs& in) {
  p.first.assign(p.n_groups + 1, 0);
  for (int h = 0; h < p.n_groups; ++h) p.first[h + 1] = p.first[h] + p.count[h];
  p.order.resize(p.first[p.n_groups]);
  p.cursor.assign(p.first.begin(), p.first.end() - 1);
  for (int i = 0; i < n; ++i)
    if (p.member(i)) p.order[p.cursor[p.code[i]]++] = i;
  p.buffer.assign(p.n_groups, 0.0);
  p.mark.assign(p.n_groups, 0);
  p.touched.clear();
  p.y_ptr.assign(n + 1, 0);
  p.y_group.clear();
  p.y_val.clear();
  for (int v = 0; v < n; ++v) {
    for (int t = in.row_ptr[v]; t < in.row_ptr[v + 1]; ++t) {
      const int h = p.code[in.col[t]];
      if (h < 0) continue;
      if (!p.mark[h]) {
        p.mark[h] = 1;
        p.touched.push_back(h);
      }
      p.buffer[h] += in.val[t];
    }
    for (int h : p.touched) {
      p.y_group.push_back(h);
      p.y_val.push_back(p.buffer[h]);
      p.buffer[h] = 0.0;
      p.mark[h] = 0;
    }
    p.touched.clear();
    p.y_ptr[v + 1] = static_cast<int>(p.y_group.size());
  }
  p.z_ptr.assign(n + 1, 0);
  p.z_group.clear();
  p.z_val.clear();
  for (int v = 0; v < n; ++v) {
    if (in.linked[v]) {
      for (int t = in.row_ptr[v]; t < in.row_ptr[v + 1]; ++t) {
        const int h = p.code[in.col[t]];
        if (h < 0 || in.col[t] == v) continue;
        if (!p.mark[h]) {
          p.mark[h] = 1;
          p.touched.push_back(h);
        }
        p.buffer[h] += in.val[t];
      }
      for (int h : p.touched) {
        p.z_group.push_back(h);
        p.z_val.push_back(p.buffer[h]);
        p.buffer[h] = 0.0;
        p.mark[h] = 0;
      }
      p.touched.clear();
    }
    p.z_ptr[v + 1] = static_cast<int>(p.z_group.size());
  }
}

// Adds row `row` of p's Y into p.buffer.
void add_row(Grouping& p, int row) {
  for (int e = p.y_ptr[row]; e < p.y_ptr[row + 1]; ++e) {
    const int h = p.y_group[e];
    if (!p.mark[h]) {
      p.mark[h] = 1;
      p.touched.push_back(h);
    }
    p.buffer[h] += p.y_val[e];
  }
}

// Clears p.buffer, returning its sum of squares.
double take_squares(Grouping& p) {
  double sum = 0.0;
  for (int h : p.touched) {
    sum += p.buffer[h] * p.buffer[h];
    p.buffer[h] = 0.0;
    p.mark[h] = 0;
  }
  p.touched.clear();
  return sum;
}

// |A_a' S A_b|^2: b's Y rows summed over each group of a.
double group_square(const Grouping& a, Grouping& b) {
  double sum = 0.0;
  for (int h = 0; h < a.n_groups; ++h) {
    for (int e = a.first[h]; e < a.first[h + 1]; ++e) add_row(b, a.order[e]);
    sum += take_squares(b);
  }
  return sum;
}

// tr(A' S Ks S A) for the stored rows Ks: the sum over their pairs (u, v)
// of <Y_u, Y_v> = delta_u delta_v [same group] + delta_u Z_v[u's group] +
// delta_v Z_u[v's group] + <Z_u, Z_v>. `within` is the pairs' first term;
// the others come from the rows u with LD off the diagonal.
double stored_square(Grouping& p, const GeneInputs& in, const Scratch& w, const int64_t* kp,
                     const int32_t* kc, double within) {
  double sum = 0.0;
  for (int u : w.sparse_rows) {
    if (!in.linked[u]) continue;
    for (int e = p.z_ptr[u]; e < p.z_ptr[u + 1]; ++e) p.buffer[p.z_group[e]] = p.z_val[e];
    for (int64_t s = kp[u]; s < kp[u + 1]; ++s) {
      const int v = kc[s], h = p.code[v];
      if (h >= 0) sum += 2.0 * in.delta[v] * p.buffer[h];
      for (int e = p.z_ptr[v]; e < p.z_ptr[v + 1]; ++e) sum += p.z_val[e] * p.buffer[p.z_group[e]];
    }
    for (int e = p.z_ptr[u]; e < p.z_ptr[u + 1]; ++e) p.buffer[p.z_group[e]] = 0.0;
  }
  return within + sum;
}

double row_square(const Grouping& p, int v) {
  double sum = 0.0;
  for (int e = p.y_ptr[v]; e < p.y_ptr[v + 1]; ++e) sum += p.y_val[e] * p.y_val[e];
  return sum;
}

// Gene g's window members and each one's ranges: the members of a group
// form a run, and as position, start and reach do not decrease along it,
// every range end moves forward with the member.
// The first index from `at` on, below `end`, whose value fails `below`,
// for values along which `below` holds on a prefix. A pointer that follows
// a member usually moves a few steps, so it looks four ahead at once, with
// loads that do not wait on each other and no branch on their values.
template <class Below>
inline int advance(const double* value, int at, int end, Below below) {
  for (;;) {
    if (at >= end) return at;
    int steps = 0;
    for (int k = 0; k < 4; ++k) {
      const int i = std::min(at + k, end - 1);
      steps += static_cast<int>((at + k < end) & below(value[i]));
    }
    at += steps;
    if (steps < 4) return at;
  }
}

void load_window(const CovarKernel& k, int64_t off, int n, Window& win) {
  win.rank.assign(n, -1);
  win.member.clear();
  for (int i = 0; i < n && k.order[off + i] >= 0; ++i) win.member.push_back(k.order[off + i]);
  const int m = win.m = static_cast<int>(win.member.size());
  win.group.resize(m);
  win.position.resize(m);
  win.start.resize(m);
  win.reach.resize(m);
  for (int a = 0; a < m; ++a) {
    const int64_t x = off + win.member[a];
    win.rank[win.member[a]] = a;
    win.group[a] = k.group[x];
    win.position[a] = k.position[x];
    win.start[a] = k.start[x];
    win.reach[a] = k.reach[x];
  }
  win.l0.resize(m);
  win.l1.resize(m);
  win.r0.resize(m);
  win.r1.resize(m);
  for (int g0 = 0, g1; g0 < m; g0 = g1) {
    for (g1 = g0; g1 < m && win.group[g1] == win.group[g0];) ++g1;
    // Before a: the members whose reach passes a's position and whose
    // start does not; after it, those from its start up to its reach.
    const double* position = win.position.data();
    const double* start = win.start.data();
    const double* reach = win.reach.data();
    int before = g0, upto = g0, from = g0, to = g0;
    for (int a = g0; a < g1; ++a) {
      const double p = position[a], s = start[a], r = reach[a];
      before = advance(reach, before, a, [p](double x) { return x <= p; });
      upto = advance(start, upto, a, [p](double x) { return x <= p; });
      from = advance(position, std::max(from, a + 1), g1, [s](double x) { return x < s; });
      to = advance(position, to, g1, [r](double x) { return x < r; });
      win.l0[a] = before;
      win.l1[a] = std::max(before, upto);
      win.r0[a] = from;
      win.r1[a] = std::max(from, to);
    }
  }
}

// Row a + 1 of running sums of `width` columns as hi + lo: row a plus x.
inline void running_row(std::vector<double>& hi, std::vector<double>& lo, int width, int a,
                        const double* x) {
  const std::size_t w = static_cast<std::size_t>(width);
  const double* h = hi.data() + a * w;
  const double* l = lo.data() + a * w;
  double* h1 = hi.data() + (a + 1) * w;
  double* l1 = lo.data() + (a + 1) * w;
  for (std::size_t c = 0; c < w; ++c) {
    h1[c] = h[c];
    l1[c] = l[c];
    add_exact(h1[c], l1[c], x[c]);
  }
}

// Column c's sum over the members in [from, to).
inline double range_sum(const std::vector<double>& hi, const std::vector<double>& lo, int width,
                        int c, int from, int to) {
  const std::size_t f = static_cast<std::size_t>(from) * width + c,
                    t = static_cast<std::size_t>(to) * width + c;
  return (hi[t] - hi[f]) + (lo[t] - lo[f]);
}

// Column c's sum over member a's window.
inline double window_sum(const Window& win, const std::vector<double>& hi,
                         const std::vector<double>& lo, int width, int c, int a) {
  return range_sum(hi, lo, width, c, win.l0[a], win.l1[a]) +
         range_sum(hi, lo, width, c, win.r0[a], win.r1[a]);
}

// Column c's sum over the members that both a's and b's windows hold.
double shared_sum(const Window& win, int width, int c, int a, int b) {
  const int ranges[2][4] = {{win.l0[a], win.l1[a], win.r0[a], win.r1[a]},
                            {win.l0[b], win.l1[b], win.r0[b], win.r1[b]}};
  double sum = 0.0;
  for (int u = 0; u < 4; u += 2)
    for (int v = 0; v < 4; v += 2) {
      const int from = std::max(ranges[0][u], ranges[1][v]),
                to = std::min(ranges[0][u + 1], ranges[1][v + 1]);
      if (from < to) sum += range_sum(win.hi, win.lo, width, c, from, to);
    }
  return sum;
}

// The window's LD rows: each linked row's entries in member columns by
// rank, and the members with any.
void load_window_rows(const GeneInputs& in, Window& win) {
  WindowRows& ld = win.ld;
  const int links = static_cast<int>(in.links.size());
  ld.ptr.resize(links + 1);
  ld.ptr[0] = 0;
  ld.rank.clear();
  ld.value.clear();
  for (int k = 0; k < links; ++k) {
    const int v = in.links[k];
    ld.row.clear();
    for (int t = in.row_ptr[v]; t < in.row_ptr[v + 1]; ++t) {
      const int c = in.col[t];
      if (c != v && win.rank[c] >= 0) ld.row.emplace_back(win.rank[c], in.val[t]);
    }
    std::sort(ld.row.begin(), ld.row.end());
    for (const auto& [r, x] : ld.row) {
      ld.rank.push_back(r);
      ld.value.push_back(x);
    }
    ld.ptr[k + 1] = static_cast<int>(ld.rank.size());
  }
  ld.hi.assign(ld.rank.size() + links, 0.0);
  ld.lo.assign(ld.rank.size() + links, 0.0);
  for (int k = 0; k < links; ++k)
    for (int t = ld.ptr[k]; t < ld.ptr[k + 1]; ++t) {
      const std::size_t j = static_cast<std::size_t>(t) + k;
      ld.hi[j + 1] = ld.hi[j];
      ld.lo[j + 1] = ld.lo[j];
      add_exact(ld.hi[j + 1], ld.lo[j + 1], ld.value[t]);
    }
  win.rows.clear();
  for (int a = 0; a < win.m; ++a) {
    const int k = in.link_id[win.member[a]];
    if (k >= 0 && ld.ptr[k] < ld.ptr[k + 1]) win.rows.push_back(a);
  }
}

// What a window's order alone fixes, once per gene and order: running
// sums of m, beta and delta, P0 = (D S D) U and U as sparse rows with
// running sums, and the LD between members.
void sum_window(const CovarData& d, int g, GeneInputs& in, Window& win) {
  if (win.summed == g && win.summed_member == win.member) return;
  win.summed = g;
  win.summed_member = win.member;
  const int m = win.m, B = d.n_burden;
  const double* beta = d.beta + in.off;
  win.hi.assign(3 * static_cast<std::size_t>(m + 1), 0.0);
  win.lo.assign(3 * static_cast<std::size_t>(m + 1), 0.0);
  for (SparseRows* rows : {&win.p0, &win.u}) {
    rows->ptr.assign(1, 0);
    rows->col.clear();
    rows->val.clear();
    rows->hi.assign(static_cast<std::size_t>(m + 1) * B, 0.0);
    rows->lo.assign(static_cast<std::size_t>(m + 1) * B, 0.0);
  }
  win.right.resize(B);
  double* dense = win.right.data();
  for (int a = 0; a < m; ++a) {
    const int i = win.member[a];
    const double values[3] = {in.md[i], beta[i], in.delta[i]};
    running_row(win.hi, win.lo, 3, a, values);
    for (const auto& [from, to] : {std::pair{&in.p0, &win.p0}, std::pair{&in.u, &win.u}}) {
      std::fill(dense, dense + B, 0.0);
      for (int t = from->ptr[i]; t < from->ptr[i + 1]; ++t) {
        dense[from->col[t]] = from->val[t];
        to->col.push_back(from->col[t]);
        to->val.push_back(from->val[t]);
      }
      to->ptr.push_back(static_cast<int>(to->col.size()));
      running_row(to->hi, to->lo, B, a, dense);
    }
  }
  load_window_rows(in, win);
}

// The burden and cross forms x_l'W x_l and 2 x_l'W x_r of X's columns, from
// each member a's later partners [r0, r1): x'W y = sum_a x_a (R y)_a +
// y_a (R x)_a, for R summing over [r0, r1). As X's rows are sparse, a
// member's nonzero x_al meets (R x)_a only in column l and its crosses'
// other columns.
void window_forms(int B, Scratch& w, const SparseRows& x, double* form) {
  Window& win = w.window;
  double* right = win.right.data();
  const int words = w.words;
  uint64_t* mask = w.mask.data();
  for (int a = 0; a < win.m; ++a) {
    const int r0 = win.r0[a], r1 = win.r1[a], t0 = x.ptr[a], t1 = x.ptr[a + 1];
    if (r0 == r1 || t0 == t1) continue;
    std::fill(mask, mask + words, uint64_t{0});
    for (int t = t0; t < t1; ++t) {
      const uint64_t* need = w.need.data() + static_cast<std::size_t>(x.col[t]) * words;
      for (int k = 0; k < words; ++k) mask[k] |= need[k];
    }
    for (int k = 0; k < words; ++k)
      for (uint64_t bits = mask[k]; bits != 0; bits &= bits - 1) {
        const int c = 64 * k + __builtin_ctzll(bits);
        right[c] = range_sum(x.hi, x.lo, B, c, r0, r1);
      }
    for (int t = t0; t < t1; ++t) {
      const int l = x.col[t];
      const double v = x.val[t];
      form[l] += 2.0 * v * right[l];
      for (int s = w.partner_ptr[l]; s < w.partner_ptr[l + 1]; ++s)
        form[B + w.partner_cross[s]] += 2.0 * v * right[w.partner_col[s]];
    }
  }
}

// Linked row k's sum over member a's window, (O W)_va for O the LD off the
// diagonal and v the row.
inline double window_row(const Window& win, int k, int a) {
  return win.ld.sum(k, win.l0[a], win.l1[a]) + win.ld.sum(k, win.r0[a], win.r1[a]);
}

// tr(W O W O), for O the LD off the diagonal: the sum over O's entries
// (y, x) of O_yx times O's sum over the block W(y) x W(x) of rows and
// columns. A block's sum is a difference of sums over the rows before a
// rank, which one sweep over the members' rows takes as it adds each to a
// Fenwick tree over the columns: as the windows' range ends do not
// decrease with rank, each row's entries are reached once per range end.
// All sums are kept as hi + lo.
double window_square(const GeneInputs& in, Window& win) {
  const WindowRows& ld = win.ld;
  const std::vector<int>& rows = win.rows;
  const std::size_t n_rows = rows.size();
  const int m = win.m;
  win.tree_hi.assign(m + 1, 0.0);
  win.tree_lo.assign(m + 1, 0.0);
  win.block_hi.assign(ld.rank.size(), 0.0);
  win.block_lo.assign(ld.rank.size(), 0.0);
  // hi + lo += sign times the sum over the columns of ranks below k.
  auto prefix = [&](int k, double sign, double& hi, double& lo) {
    for (; k > 0; k -= k & -k) {
      add_exact(hi, lo, sign * win.tree_hi[k]);
      lo += sign * win.tree_lo[k];
    }
  };
  const std::vector<int>* ends[4] = {&win.l0, &win.l1, &win.r0, &win.r1};
  std::size_t next[4] = {0, 0, 0, 0};
  for (std::size_t i = 0;; ++i) {
    // The rows of ranks below a are in the tree: take the sums for the
    // windows' row ranges that start (less) or end (plus) at or before a.
    const int a = i < n_rows ? rows[i] : m;
    for (int s = 0; s < 4; ++s) {
      const std::vector<int>& end = *ends[s];
      const std::vector<int>& other = *ends[s ^ 1];
      const double sign = s & 1 ? 1.0 : -1.0;
      for (; next[s] < n_rows && end[rows[next[s]]] <= a; ++next[s]) {
        const int ry = rows[next[s]];
        if (end[ry] == other[ry]) continue;
        const int y = in.link_id[win.member[ry]];
        for (int t = ld.ptr[y]; t < ld.ptr[y + 1]; ++t) {
          const int rx = ld.rank[t];
          double& hi = win.block_hi[t];
          double& lo = win.block_lo[t];
          if (win.l0[rx] < win.l1[rx]) {
            prefix(win.l1[rx], sign, hi, lo);
            prefix(win.l0[rx], -sign, hi, lo);
          }
          if (win.r0[rx] < win.r1[rx]) {
            prefix(win.r1[rx], sign, hi, lo);
            prefix(win.r0[rx], -sign, hi, lo);
          }
        }
      }
    }
    if (i == n_rows) break;
    const int u = in.link_id[win.member[a]];
    for (int t = ld.ptr[u]; t < ld.ptr[u + 1]; ++t)
      for (int k = ld.rank[t] + 1; k <= m; k += k & -k)
        add_exact(win.tree_hi[k], win.tree_lo[k], ld.value[t]);
  }
  double square = 0.0;
  for (const int a : rows) {
    const int y = in.link_id[win.member[a]];
    for (int t = ld.ptr[y]; t < ld.ptr[y + 1]; ++t)
      square += ld.value[t] * (win.block_hi[t] + win.block_lo[t]);
  }
  return square;
}

void kernel_moments(const CovarData& d, const CovarKernel& kernel, int g, GeneInputs& in,
                    Scratch& w) {
  const int B = d.n_burden, nd = d.n_diag, nb = d.n_base;
  const int added = kernel.with_indep ? 2 : 1, width = nb + added, last = added - 1;
  const int64_t off = in.off;
  const int n = in.n;
  double* pair = kernel.pair_trace + static_cast<std::size_t>(g) * added * width;
  double* trace = kernel.trace + static_cast<std::size_t>(g) * added;
  double* quad = kernel.quadform + static_cast<std::size_t>(g) * added;
  double* numer = kernel.numerator + static_cast<std::size_t>(g) * width;
  double* denom = kernel.denominator + static_cast<std::size_t>(g) * width;
  std::fill(pair, pair + added * width, 0.0);
  std::fill(trace, trace + added, 0.0);
  std::fill(quad, quad + added, 0.0);
  std::fill(numer, numer + width, 0.0);
  std::fill(denom, denom + width, 0.0);
  const int64_t* kp = kernel.indptr + off;
  const int32_t* kc = kernel.indices;
  // A grouped gene's K is C - (its stored rows) for C the outer grouping's
  // complete kernel or, split by an inner grouping that refines it with the
  // same members, the pairs of an outer group that are apart in the inner
  // one: C = A A' - A2 A2'. Every moment of C costs a pass over the LD. A
  // window kernel's grouped gene has the window's pairs W in place of C,
  // whose moments cost a pass over its members and its LD.
  Grouping& outer = w.outer;
  Grouping& inner = w.inner;
  Window& win = w.window;
  const bool complete = kernel.grouped != nullptr && kernel.grouped[g];
  const bool windowed = complete && kernel.order != nullptr;
  const bool grouped = complete && !windowed;
  bool split = false;
  w.degree.assign(n, 0);
  if (windowed) {
    load_window(kernel, off, n, win);
    for (int a = 0; a < win.m; ++a)
      w.degree[win.member[a]] = (win.l1[a] - win.l0[a]) + (win.r1[a] - win.r0[a]);
    for (int i = 0; i < n; ++i) w.degree[i] -= kp[i + 1] - kp[i];
  } else if (grouped) {
    count_groups(outer, kernel.group + off, n);
    if (kernel.subgroup != nullptr) {
      count_groups(inner, kernel.subgroup + off, n);
      split = inner.n_groups > 0;
    }
    for (int i = 0; i < n; ++i) {
      if (outer.member(i))
        w.degree[i] = split ? outer.count[outer.code[i]] - inner.count[inner.code[i]]
                            : outer.count[outer.code[i]] - 1;
      w.degree[i] -= kp[i + 1] - kp[i];
    }
  } else {
    for (int i = 0; i < n; ++i) w.degree[i] = kp[i + 1] - kp[i];
  }
  int64_t ordered = 0;
  for (int i = 0; i < n; ++i) ordered += w.degree[i];
  kernel.pair_counts[g] = ordered / 2;
  kernel.eligible[g] = ordered > 0;
  if (ordered == 0) return;

  prepare(d, g, in, w);
  const double* beta = d.beta + off;
  const std::vector<double>& md = in.md;
  const std::vector<int>& row_ptr = in.row_ptr;
  const std::vector<int>& col = in.col;
  const std::vector<double>& val = in.val;
  auto W = [&](int i, int k) { return in.W[static_cast<std::size_t>(i) * nd + k]; };
  auto degree = [&](int i) { return static_cast<double>(w.degree[i]); };
  // Rows with stored entries, and the rows K pairs: every other row of K,
  // K S, S K and K R is zero.
  w.sparse_rows.clear();
  for (int i = 0; i < n; ++i)
    if (kp[i + 1] > kp[i]) w.sparse_rows.push_back(i);
  if (complete) {
    w.active.clear();
    for (int i = 0; i < n; ++i)
      if (windowed ? win.rank[i] >= 0 : outer.member(i)) w.active.push_back(i);
  } else {
    w.active = w.sparse_rows;
  }

  // K m, b'K b, m'K m and sum_i delta_i (K delta)_i, first of the stored
  // rows.
  const std::vector<double>& delta = in.delta;
  w.kmu.assign(n, 0.0);
  double mkm = 0.0, bkb = 0.0, diagonal_pair = 0.0, window_pair = 0.0, mwm = 0.0;
  for (int i : w.sparse_rows) {
    double km = 0.0, kb = 0.0, kd = 0.0;
    for (int64_t t = kp[i]; t < kp[i + 1]; ++t) {
      const int j = kc[t];
      km += md[j];
      kb += beta[j];
      kd += delta[j];
    }
    w.kmu[i] = km;
    mkm += md[i] * km;
    bkb += beta[i] * kb;
    diagonal_pair += delta[i] * kd;
  }
  // The trace of K S, tr(K S K S) and the diagonal pair weights
  // sum_r (K S)_rv S_rv of the stored rows. With S = diag(delta) + O,
  // tr(K S K S) = sum_i delta_i (K delta)_i + sum_rc O_rc (K S K + K diag(delta) K)_rc,
  // and as K is zero on the diagonal, a row r of K S is zero at r and on the
  // rest of S_r unless S_r has LD off the diagonal: only those rows gather
  // (K S)_r, and with it diag(delta) on K_r.
  w.ks.assign(n, 0.0);
  w.kd.assign(n, 0.0);
  w.dpw.assign(n, 0.0);
  w.near_mark.assign(n, 0);
  w.near.clear();
  double stored = 0.0, self_pair = diagonal_pair;
  for (int r : w.sparse_rows) {
    if (!in.linked[r]) continue;
    for (int64_t s = kp[r]; s < kp[r + 1]; ++s) {
      const int j = kc[s];
      w.kd[j] = delta[j];
      for (int t = row_ptr[j]; t < row_ptr[j + 1]; ++t) w.ks[col[t]] += val[t];
    }
    stored += w.ks[r];
    for (int t = row_ptr[r]; t < row_ptr[r + 1]; ++t) {
      const int c = col[t];
      w.dpw[c] += w.ks[c] * val[t];
      if (!w.near_mark[c]) {
        w.near_mark[c] = 1;
        w.near.push_back(c);
      }
      if (c == r) continue;
      double sum = 0.0;
      for (int64_t s = kp[c]; s < kp[c + 1]; ++s) sum += w.ks[kc[s]] + w.kd[kc[s]];
      self_pair += val[t] * sum;
    }
    for (int64_t s = kp[r]; s < kp[r + 1]; ++s) {
      const int j = kc[s];
      w.kd[j] = 0.0;
      for (int t = row_ptr[j]; t < row_ptr[j + 1]; ++t) w.ks[col[t]] = 0.0;
    }
  }
  if (grouped) {
    // C v for v = m and b from group sums, less the stored rows; split, the
    // members' own terms cancel.
    auto sum_mb = [&](Grouping& p) {
      p.sums.assign(2 * static_cast<std::size_t>(p.n_groups), 0.0);
      for (int i : w.active) {
        p.sums[2 * p.code[i]] += md[i];
        p.sums[2 * p.code[i] + 1] += beta[i];
      }
    };
    sum_mb(outer);
    if (split) sum_mb(inner);
    double mcm = 0.0, bcb = 0.0, stored_c = 0.0;
    for (int h = 0; h < outer.n_groups; ++h) {
      mcm += outer.sums[2 * h] * outer.sums[2 * h];
      bcb += outer.sums[2 * h + 1] * outer.sums[2 * h + 1];
    }
    for (int h = 0; split && h < inner.n_groups; ++h) {
      mcm -= inner.sums[2 * h] * inner.sums[2 * h];
      bcb -= inner.sums[2 * h + 1] * inner.sums[2 * h + 1];
    }
    for (int i : w.active) {
      const double own = split ? inner.sums[2 * inner.code[i]] : md[i];
      if (!split) {
        mcm -= md[i] * md[i];
        bcb -= beta[i] * beta[i];
      }
      w.kmu[i] = (outer.sums[2 * outer.code[i]] - own) - w.kmu[i];
      for (int t = row_ptr[i]; t < row_ptr[i + 1]; ++t) {
        const int j = col[t];
        if (j != i && outer.code[j] == outer.code[i] && !(split && inner.code[j] == inner.code[i]))
          stored_c += val[t];
      }
    }
    mkm = mcm - mkm;
    bkb = bcb - bkb;
    stored = stored_c - stored;
  } else if (windowed) {
    // W v for v = m, b and delta from running sums along the window, less
    // the stored rows, and tr(W S) from S's entries off the diagonal.
    sum_window(d, g, in, win);
    double bwb = 0.0, stored_w = 0.0;
    mwm = 0.0;
    window_pair = 0.0;
    win.wm.resize(win.m);
    for (int a = 0; a < win.m; ++a) {
      const int i = win.member[a];
      const double km = win.wm[a] = window_sum(win, win.hi, win.lo, 3, 0, a);
      mwm += md[i] * km;
      bwb += beta[i] * window_sum(win, win.hi, win.lo, 3, 1, a);
      window_pair += delta[i] * window_sum(win, win.hi, win.lo, 3, 2, a);
      w.kmu[i] = km - w.kmu[i];
    }
    for (const int a : win.rows) stored_w += window_row(win, in.link_id[win.member[a]], a);
    mkm = mwm - mkm;
    bkb = bwb - bkb;
    stored = stored_w - stored;
  }
  trace[last] = stored - mkm;
  quad[last] = bkb;

  // A = (D S D) K m. An explicit kernel's K m is zero off its rows, and only
  // its rows of A are read; its diagonal pair weights take the rest from Q.
  w.Ak.assign(n, 0.0);
  if (complete) {
    for (int i = 0; i < n; ++i)
      for (int t = row_ptr[i]; t < row_ptr[i + 1]; ++t) w.Ak[i] += val[t] * w.kmu[col[t]];
  } else {
    for (int i : w.active)
      for (int t = row_ptr[i]; t < row_ptr[i + 1]; ++t) w.Ak[i] += val[t] * w.kmu[col[t]];
  }
  if (grouped) {
    // With X = diag(x): tr(C S C S) = |A'S A|^2 - 2 sum_i x_i |Y_i|^2 +
    // sum_ij x_i x_j S_ij^2, or split |A'S A|^2 - 2 |A'S A2|^2 +
    // |A2'S A2|^2; tr(C S Ks S) = tr(A'S Ks S A) - sum_i x_i (S Ks S)_ii,
    // or split tr(A'S Ks S A) - tr(A2'S Ks S A2); and (S C S)_vv = |Y_v|^2 -
    // sum_i x_i S_vi^2, or split |Y_v|^2 - |Y2_v|^2. The stored pairs are
    // all within an outer group and, split, all across inner ones.
    group_rows(outer, n, in);
    double ccss = group_square(outer, outer),
           cskss = stored_square(outer, in, w, kp, kc, diagonal_pair);
    if (split) {
      group_rows(inner, n, in);
      ccss += -2.0 * group_square(outer, inner) + group_square(inner, inner);
      cskss -= stored_square(inner, in, w, kp, kc, 0.0);
    } else {
      for (int i : w.active) {
        double xs = 0.0;
        for (int t = row_ptr[i]; t < row_ptr[i + 1]; ++t)
          if (outer.member(col[t])) xs += val[t] * val[t];
        ccss += -2.0 * row_square(outer, i) + xs;
        cskss -= w.dpw[i];
      }
    }
    // K = C - Ks: tr(K S K S) = tr(C S C S) - 2 tr(C S Ks S) + tr(Ks S Ks S).
    self_pair = ccss - 2.0 * cskss + self_pair;
    for (int v = 0; v < n; ++v) {
      double scs = row_square(outer, v);
      if (split) {
        scs -= row_square(inner, v);
      } else {
        for (int t = row_ptr[v]; t < row_ptr[v + 1]; ++t)
          if (outer.member(col[t])) scs -= val[t] * val[t];
      }
      w.dpw[v] = scs - w.dpw[v];
    }
  } else if (windowed) {
    // With O_xy = S_xy off the diagonal, tr(W S W S) = sum_i delta_i
    // (W delta)_i + 2 sum_xy O_xy (W diag(delta) W)_xy + tr(W O W O); only
    // entries between members count.
    const WindowRows& ld = win.ld;
    const std::vector<int>& link_id = in.link_id;
    double wsws = window_pair + window_square(in, win);
    for (const int a : win.rows) {
      const int x = link_id[win.member[a]];
      for (int t = ld.ptr[x]; t < ld.ptr[x + 1]; ++t)
        wsws += 2.0 * ld.value[t] * shared_sum(win, 3, 2, a, ld.rank[t]);
    }
    // tr(W S Ks S) sums (S W S)_uv = delta_u delta_v + delta_u (W O)_uv +
    // (O W)_uv delta_v + (O W O)_uv over the stored pairs (u, v), all of
    // which W pairs; over these symmetric pairs the middle terms sum alike,
    // and only rows u with LD off the diagonal have (O W)_uv.
    double wsks = diagonal_pair;
    for (int u : w.sparse_rows) {
      const int ku = link_id[u];
      if (ku < 0) continue;
      for (int64_t s = kp[u]; s < kp[u + 1]; ++s) {
        const int v = kc[s], kv = link_id[v];
        wsks += 2.0 * delta[v] * window_row(win, ku, win.rank[v]);
        if (kv < 0) continue;
        for (int t = ld.ptr[ku]; t < ld.ptr[ku + 1]; ++t)
          wsks += ld.value[t] * window_row(win, kv, ld.rank[t]);
      }
    }
    self_pair = wsws - 2.0 * wsks + self_pair;
    // (S W S)_vv = 2 delta_v (O W)_vv + (O W O)_vv, zero unless S_v has LD
    // off the diagonal.
    for (int v = 0; v < n; ++v) {
      const int k = link_id[v];
      double sws = 0.0;
      if (k >= 0) {
        if (win.rank[v] >= 0) sws = 2.0 * delta[v] * window_row(win, k, win.rank[v]);
        for (int t = ld.ptr[k]; t < ld.ptr[k + 1]; ++t)
          sws += ld.value[t] * window_row(win, k, ld.rank[t]);
      }
      w.dpw[v] = sws - w.dpw[v];
    }
  }
  double akk = 0.0;
  for (int i : w.active) akk += w.Ak[i] * w.kmu[i];
  self_pair += -2.0 * akk + mkm * mkm;
  // The diagonal pair weights are dpw_v - 2 m_v A_v + m_v^2 m'K m; dpw is
  // whole in a grouped gene and holds only its stored part otherwise.
  if (complete)
    for (int v = 0; v < n; ++v) w.dpw[v] += -2.0 * md[v] * w.Ak[v] + md[v] * md[v] * mkm;
  auto pair_weight = [&](int v) {
    return complete ? w.dpw[v] : w.dpw[v] - 2.0 * md[v] * w.Ak[v] + md[v] * md[v] * mkm;
  };

  // K P0 and K U on the rows K pairs. With P = P0 - m aU' for aU = U'm,
  // P'K P = P0'K P0 - aU z' - z aU' + (m'K m) aU aU' for z = P0'K m, so P0's
  // sparse rows serve every kernel.
  const SparseRows& p0 = in.p0;
  const SparseRows& u = in.u;
  auto KP = [&](int i) { return w.KP.data() + static_cast<std::size_t>(i) * B; };
  auto KU = [&](int i) { return w.KU.data() + static_cast<std::size_t>(i) * B; };
  for (int i : w.sparse_rows) {
    double* kp_i = KP(i);
    double* ku_i = KU(i);
    for (int64_t s = kp[i]; s < kp[i + 1]; ++s) {
      const int j = kc[s];
      for (int t = p0.ptr[j]; t < p0.ptr[j + 1]; ++t) kp_i[p0.col[t]] += p0.val[t];
      for (int t = u.ptr[j]; t < u.ptr[j + 1]; ++t) ku_i[u.col[t]] += u.val[t];
    }
  }
  if (grouped) {
    // C X for X = P0 and U from group sums, less the stored rows and, unless
    // split, each row's own.
    auto sum_pu = [&](Grouping& p) {
      p.sums.assign(2 * static_cast<std::size_t>(p.n_groups) * B, 0.0);
      for (int i : w.active) {
        double* sums = p.sums.data() + 2 * static_cast<std::size_t>(p.code[i]) * B;
        for (int t = p0.ptr[i]; t < p0.ptr[i + 1]; ++t) sums[p0.col[t]] += p0.val[t];
        for (int t = u.ptr[i]; t < u.ptr[i + 1]; ++t) sums[B + u.col[t]] += u.val[t];
      }
    };
    sum_pu(outer);
    if (split) sum_pu(inner);
    for (int i : w.active) {
      double* kp_i = KP(i);
      double* ku_i = KU(i);
      const double* sums = outer.sums.data() + 2 * static_cast<std::size_t>(outer.code[i]) * B;
      if (split) {
        const double* own = inner.sums.data() + 2 * static_cast<std::size_t>(inner.code[i]) * B;
        for (int b = 0; b < B; ++b) {
          kp_i[b] = (sums[b] - own[b]) - kp_i[b];
          ku_i[b] = (sums[B + b] - own[B + b]) - ku_i[b];
        }
      } else {
        for (int b = 0; b < B; ++b) {
          kp_i[b] = sums[b] - kp_i[b];
          ku_i[b] = sums[B + b] - ku_i[b];
        }
        for (int t = p0.ptr[i]; t < p0.ptr[i + 1]; ++t) kp_i[p0.col[t]] -= p0.val[t];
        for (int t = u.ptr[i]; t < u.ptr[i + 1]; ++t) ku_i[u.col[t]] -= u.val[t];
      }
    }
  }
  // Every burden form x_l'K x_l and cross form 2 x_l'K x_r of P0, U and
  // U'diag(degree) U, each summed over the rows in order; KP and KU are zero
  // again after it, for the gene's next kernel.
  const int nc = static_cast<int>(d.cross_index.size()), nf = B + nc;
  w.forms.assign(3 * static_cast<std::size_t>(nf), 0.0);
  double* form_p = w.forms.data();
  double* form_u = form_p + nf;
  double* form_d = form_u + nf;
  // A window kernel's forms are the window's, from the order's sparse rows
  // and running sums, less the stored pairs'.
  if (windowed) {
    window_forms(B, w, win.p0, form_p);
    window_forms(B, w, win.u, form_u);
  }
  const double sign = windowed ? -1.0 : 1.0;
  for (int i : windowed ? w.sparse_rows : w.active) {
    add_forms(w, B, p0, i, KP(i), sign, form_p);
    add_forms(w, B, u, i, KU(i), sign, form_u);
    std::fill(KP(i), KP(i) + B, 0.0);
    std::fill(KU(i), KU(i) + B, 0.0);
  }
  std::vector<double>& z = w.z;
  z.assign(B, 0.0);
  for (int i : w.active) {
    add_square_forms(w, B, u, i, degree(i), form_d);
    for (int t = p0.ptr[i]; t < p0.ptr[i + 1]; ++t) z[p0.col[t]] += w.kmu[i] * p0.val[t];
  }
  add_rank_one(d, in.aU, z.data(), mkm, form_p);
  const double scale = static_cast<double>(ordered);
  double* covar = pair + static_cast<std::size_t>(last) * width;
  for (int f = 0; f < nf; ++f) {
    const int k = f < B ? d.burden_index[f] : d.cross_index[f - B];
    covar[k] = form_p[f];
    numer[k] = form_u[f] / scale;
    denom[k] = form_d[f] / scale;
  }
  if (complete) {
    for (int k = 0; k < nd; ++k) {
      double sum = 0.0;
      for (int v = 0; v < n; ++v) sum += W(v, k) * w.dpw[v];
      covar[d.diag_index[k]] = sum;
    }
  } else {
    // sum_v W_vk (dpw_v - 2 m_v A_v + m_v^2 m'K m), with sum_v W_vk m_v A_v =
    // sum_t (K m)_t Q_tk by the symmetry of D S D.
    std::vector<double>& sums = w.diag_sums;
    sums.assign(nd, 0.0);
    for (int v : w.near)
      for (int k = 0; k < nd; ++k) sums[k] += W(v, k) * w.dpw[v];
    for (int t : w.active) {
      const double* q = q_row(d, in, t);
      for (int k = 0; k < nd; ++k) sums[k] -= 2.0 * w.kmu[t] * q[k];
    }
    for (int k = 0; k < nd; ++k) covar[d.diag_index[k]] = sums[k] + mkm * in.wmd2[k];
  }
  covar[width - 1] = self_pair;
  for (std::size_t q = 0; q < d.independent_index.size(); ++q) {
    double sum = 0.0;
    for (int i : w.active) sum += degree(i) * W(i, d.independent_column[q]);
    denom[d.independent_index[q]] = sum / scale;
  }
  numer[width - 1] = 1.0;
  if (!kernel.with_indep) return;

  // The diagonal kernel on the paired variants, c = 1[degree > 0], all of
  // them rows K pairs. Its forms are P'diag(c) P = P0'diag(c) P0 - aU y' -
  // y aU' + (m'diag(c) m) aU aU' for y = P0'diag(c) m.
  w.member.assign(n, 0.0);
  for (int i = 0; i < n; ++i) w.member[i] = w.degree[i] > 0 ? 1.0 : 0.0;
  const std::vector<double>& c = w.member;
  double* indep = pair;
  double member_mean2 = 0.0, member_dpw = 0.0, member_degree = 0.0;
  std::fill(form_p, form_p + nf, 0.0);
  z.assign(B, 0.0);
  for (int i : w.active) {
    if (c[i] == 0.0) continue;
    trace[0] += in.delta[i] - md[i] * md[i];
    quad[0] += beta[i] * beta[i];
    member_mean2 += md[i] * md[i];
    member_dpw += pair_weight(i);
    member_degree += degree(i);
    add_square_forms(w, B, p0, i, 1.0, form_p);
    for (int t = p0.ptr[i]; t < p0.ptr[i + 1]; ++t) z[p0.col[t]] += md[i] * p0.val[t];
  }
  add_rank_one(d, in.aU, z.data(), member_mean2, form_p);
  for (int f = 0; f < nf; ++f) indep[f < B ? d.burden_index[f] : d.cross_index[f - B]] = form_p[f];
  // sum_uv c_u R_uv^2 x_v for x each diagonal column and c itself.
  std::vector<double> squared(nd + 1, 0.0), crossed(nd + 1, 0.0), weighted(in.wmd2);
  weighted.push_back(member_mean2);
  for (int u = 0; u < n; ++u) {
    if (c[u] == 0.0) continue;
    for (int t = row_ptr[u]; t < row_ptr[u + 1]; ++t) {
      const int v = col[t];
      const double a = val[t], a2 = a * a, am = md[u] * a * md[v];
      for (int k = 0; k < nd; ++k) {
        squared[k] += a2 * W(v, k);
        crossed[k] += am * W(v, k);
      }
      squared[nd] += a2 * c[v];
      crossed[nd] += am * c[v];
    }
  }
  for (int k = 0; k <= nd; ++k) {
    const double value = squared[k] - 2.0 * crossed[k] + member_mean2 * weighted[k];
    if (k < nd)
      indep[d.diag_index[k]] = value;
    else
      indep[nb] = value;
  }
  indep[nb + 1] = covar[nb] = member_dpw;
  denom[nb] = member_degree / scale;
}

}  // namespace

void covar_moments(const CovarData& data) {
  GeneInputs inputs;
  Scratch scratch;
  const int B = data.n_burden, nc = static_cast<int>(data.cross_index.size());
  scratch.cross_of.assign(static_cast<std::size_t>(B) * B, -1);
  scratch.partner_ptr.assign(B + 1, 0);
  for (int c = 0; c < nc; ++c) {
    const int l = data.cross_left[c], r = data.cross_right[c];
    scratch.cross_of[static_cast<std::size_t>(l) * B + r] = c;
    scratch.cross_of[static_cast<std::size_t>(r) * B + l] = c;
    ++scratch.partner_ptr[l + 1];
    ++scratch.partner_ptr[r + 1];
  }
  for (int b = 0; b < B; ++b) scratch.partner_ptr[b + 1] += scratch.partner_ptr[b];
  scratch.partner_cross.resize(2 * static_cast<std::size_t>(nc));
  scratch.partner_col.resize(2 * static_cast<std::size_t>(nc));
  std::vector<int> fill(scratch.partner_ptr.begin(), scratch.partner_ptr.end() - 1);
  for (int c = 0; c < nc; ++c) {
    const int l = data.cross_left[c], r = data.cross_right[c];
    scratch.partner_cross[fill[l]] = c;
    scratch.partner_col[fill[l]++] = r;
    scratch.partner_cross[fill[r]] = c;
    scratch.partner_col[fill[r]++] = l;
  }
  const int words = scratch.words = (B + 63) / 64;
  scratch.mask.resize(words);
  scratch.need.assign(static_cast<std::size_t>(B) * words, 0);
  auto add = [&](int l, int c) {
    scratch.need[static_cast<std::size_t>(l) * words + c / 64] |= uint64_t{1} << (c % 64);
  };
  for (int l = 0; l < B; ++l) {
    add(l, l);
    for (int s = scratch.partner_ptr[l]; s < scratch.partner_ptr[l + 1]; ++s)
      add(l, scratch.partner_col[s]);
  }
  for (int g = 0; g < data.n_genes; ++g) {
    inputs.off = data.gene_offset[g];
    inputs.n = static_cast<int>(data.gene_offset[g + 1] - inputs.off);
    inputs.ready = false;
    for (const CovarKernel& kernel : data.kernels) kernel_moments(data, kernel, g, inputs, scratch);
  }
}

KernelCheck covar_kernel_pattern(int n_genes, const int64_t* gene_offset, const KernelRows& pairs,
                                 const KernelRows* minus, const uint8_t* support,
                                 const uint8_t* grouped, const int32_t* group,
                                 const int32_t* subgroup, const double* position,
                                 const double* start, const double* reach,
                                 std::vector<int64_t>& out_indptr,
                                 std::vector<int32_t>& out_indices,
                                 std::vector<int32_t>& out_order) {
  const int64_t rows = gene_offset[n_genes];
  int64_t stored = pairs.offset(rows) - pairs.offset(0);
  if (minus != nullptr) stored += minus->offset(rows) - minus->offset(0);
  out_indptr.assign(static_cast<std::size_t>(rows) + 1, 0);
  out_indices.clear();
  out_indices.reserve(static_cast<std::size_t>(stored));
  const bool window = position != nullptr;
  out_order.assign(window ? static_cast<std::size_t>(rows) : 0, -1);
  std::vector<std::pair<int64_t, double>> entries;
  std::vector<int64_t> cursor;
  std::vector<int32_t> members, rank;
  for (int g = 0; g < n_genes; ++g) {
    const int64_t off = gene_offset[g], n = gene_offset[g + 1] - off;
    const bool is_grouped = grouped != nullptr && grouped[g];
    // The gene's stored rows, and the rows it must leave empty.
    const KernelRows& kernel = is_grouped ? *minus : pairs;
    const KernelRows* empty = is_grouped ? &pairs : minus;
    const int misplaced = is_grouped ? kPairsInGroups : kOutsideGroups;
    const bool windowed = window && is_grouped;
    if (windowed) {
      // The members by group, position and reach, which must not decrease
      // along a group, and each one's rank in that order.
      members.clear();
      for (int64_t i = 0; i < n; ++i)
        if (group[off + i] >= 0) members.push_back(static_cast<int32_t>(i));
      const auto before = [&](int32_t a, int32_t b) {
        const int64_t x = off + a, y = off + b;
        if (group[x] != group[y]) return group[x] < group[y];
        if (position[x] != position[y]) return position[x] < position[y];
        if (reach[x] != reach[y]) return reach[x] < reach[y];
        return a < b;
      };
      if (!std::is_sorted(members.begin(), members.end(), before))
        std::sort(members.begin(), members.end(), before);
      rank.assign(n, -1);
      for (std::size_t k = 0; k < members.size(); ++k) {
        const int64_t x = off + members[k];
        const int64_t previous = k > 0 ? off + members[k - 1] : -1;
        if (previous >= 0 && group[previous] == group[x] && reach[x] < reach[previous])
          return {kWindowOrder, x};
        rank[members[k]] = static_cast<int32_t>(k);
        out_order[off + k] = members[k];
      }
    }
    // Whether the window pairs the gene's variants x and y.
    auto in_window = [&](int64_t x, int64_t y) {
      int64_t a = rank[x], b = rank[y];
      if (a < 0 || b < 0 || group[off + x] != group[off + y]) return false;
      if (a > b) std::swap(a, b);
      const int64_t u = off + members[a], v = off + members[b];
      return position[v] >= start[u] && position[v] < reach[u];
    };
    for (int64_t i = 0; i < n; ++i) {
      const int64_t r = off + i, begin = kernel.offset(r), end = kernel.offset(r + 1);
      if (is_grouped && group[r] >= 0 && !support[r]) return {kOutsideSupport, r};
      if (empty != nullptr) {
        for (int64_t t = empty->offset(r); t < empty->offset(r + 1); ++t) {
          const int64_t j = empty->column(t) - off;
          if (j < 0 || j >= n) return {kOutsideGene, r};
          if (empty->data[t] != 0.0) return {misplaced, r};
        }
      }
      auto accept = [&](int64_t column, double value) {
        if (value == 0.0) return int{kKernelValid};
        if (!std::isfinite(value)) return int{kNotFinite};
        if (value < 0.0) return int{kNegative};
        if (value != 1.0) return int{kNotBinary};
        if (column == i) return int{kOnDiagonal};
        if (!support[r]) return int{kOutsideSupport};
        if (windowed) {
          if (!in_window(i, column)) return int{kOutsideWindow};
        } else if (is_grouped && (group[r] < 0 || group[off + column] != group[r] ||
                                  (subgroup != nullptr && subgroup[r] >= 0 &&
                                   subgroup[off + column] == subgroup[r]))) {
          return int{kOutsideGroups};
        }
        out_indices.push_back(static_cast<int32_t>(column));
        return int{kKernelValid};
      };
      // Rows usually arrive sorted without duplicates; others are sorted
      // and their duplicates summed first.
      bool canonical = true;
      for (int64_t t = begin, previous = -1; t < end; ++t) {
        const int64_t j = kernel.column(t) - off;
        if (j < 0 || j >= n) return {kOutsideGene, r};
        canonical = canonical && j > previous;
        previous = j;
      }
      if (canonical) {
        for (int64_t t = begin; t < end; ++t)
          if (const int failure = accept(kernel.column(t) - off, kernel.data[t])) return {failure, r};
      } else {
        entries.clear();
        for (int64_t t = begin; t < end; ++t) entries.emplace_back(kernel.column(t) - off, kernel.data[t]);
        std::stable_sort(entries.begin(), entries.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        for (std::size_t e = 0; e < entries.size();) {
          const int64_t column = entries[e].first;
          double value = 0.0;
          for (; e < entries.size() && entries[e].first == column; ++e) value += entries[e].second;
          if (const int failure = accept(column, value)) return {failure, r};
        }
      }
      out_indptr[r + 1] = static_cast<int64_t>(out_indices.size());
    }
    // Symmetric: scanning rows in order, the mirror (j, i) of each upper
    // entry (i, j) is the next unmatched lower entry of row j, and every
    // lower entry of row i is matched before row i is reached.
    cursor.assign(out_indptr.begin() + off, out_indptr.begin() + off + n);
    for (int64_t i = 0; i < n; ++i) {
      const int64_t r = off + i, end = out_indptr[r + 1];
      int64_t t = out_indptr[r];
      while (t < end && out_indices[t] < i) ++t;
      if (cursor[i] != t) return {kAsymmetric, r};
      for (; t < end; ++t) {
        const int64_t j = out_indices[t];
        if (cursor[j] == out_indptr[off + j + 1] || out_indices[cursor[j]] != i)
          return {kAsymmetric, r};
        ++cursor[j];
      }
    }
  }
  return {};
}

}  // namespace kasm
