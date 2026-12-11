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

// One gene's inputs that every kernel shares, built when the first kernel
// with pairs in the gene needs them: its aligned LD (row_ptr, col, val), the
// LD's diagonal delta, whether each row has LD off the diagonal (linked),
// the scaled mean md, the designs U and W variant-major, m'U,
// sum_v W_vk m_v^2, and, a row at a time as kernels reach them, P = R U and
// Q = (D S D)(W o m).
struct GeneInputs {
  int n = 0;
  int64_t off = 0;
  bool ready = false;
  std::vector<int> inv, row_ptr, col;
  std::vector<double> val, delta, md, U, W, aU, wmd2, P, Q;
  std::vector<char> linked, has_p, has_q;
};

// Per-kernel scratch; KP, KU, ks and kd stay zero outside the kernel in use.
struct Scratch {
  std::vector<int> active, sparse_rows, near;
  std::vector<int64_t> degree;
  std::vector<double> KP, KU, kmu, Ak, dpw, ks, kd, member, diag_sums, forms;
  std::vector<char> near_mark;
  Grouping outer, inner;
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

void prepare(const CovarData& d, int g, GeneInputs& in, Scratch& w) {
  if (in.ready) return;
  in.ready = true;
  const int n = in.n, B = d.n_burden;
  align_gene(d.panel, g, n, in.off, in.inv, in.row_ptr, in.col, in.val, in.md);
  in.delta.assign(n, 0.0);
  in.linked.assign(n, 0);
  for (int i = 0; i < n; ++i)
    for (int t = in.row_ptr[i]; t < in.row_ptr[i + 1]; ++t) {
      if (in.col[t] == i)
        in.delta[i] += in.val[t];
      else
        in.linked[i] = 1;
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
  in.P.resize(static_cast<std::size_t>(n) * B);
  in.has_p.assign(n, 0);
  in.Q.resize(static_cast<std::size_t>(n) * nd);
  in.has_q.assign(n, 0);
  w.KP.assign(static_cast<std::size_t>(n) * B, 0.0);
  w.KU.assign(static_cast<std::size_t>(n) * B, 0.0);
}

// Row i of P = R U.
const double* p_row(const CovarData& d, GeneInputs& in, int i) {
  const int B = d.n_burden;
  double* p = in.P.data() + static_cast<std::size_t>(i) * B;
  if (in.has_p[i]) return p;
  in.has_p[i] = 1;
  std::fill(p, p + B, 0.0);
  for (int t = in.row_ptr[i]; t < in.row_ptr[i + 1]; ++t) {
    const double* u = in.U.data() + static_cast<std::size_t>(in.col[t]) * B;
    for (int b = 0; b < B; ++b) p[b] += in.val[t] * u[b];
  }
  for (int b = 0; b < B; ++b) p[b] -= in.md[i] * in.aU[b];
  return p;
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
  // one: C = A A' - A2 A2'. Every moment of C costs a pass over the LD.
  Grouping& outer = w.outer;
  Grouping& inner = w.inner;
  const bool grouped = kernel.grouped != nullptr && kernel.grouped[g];
  bool split = false;
  w.degree.assign(n, 0);
  if (grouped) {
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
  auto U = [&](int i, int b) { return in.U[static_cast<std::size_t>(i) * B + b]; };
  auto W = [&](int i, int k) { return in.W[static_cast<std::size_t>(i) * nd + k]; };
  auto degree = [&](int i) { return static_cast<double>(w.degree[i]); };
  // Rows with stored entries, and the rows K pairs: every other row of K,
  // K S, S K and K R is zero.
  w.sparse_rows.clear();
  for (int i = 0; i < n; ++i)
    if (kp[i + 1] > kp[i]) w.sparse_rows.push_back(i);
  if (grouped) {
    w.active.clear();
    for (int i = 0; i < n; ++i)
      if (outer.member(i)) w.active.push_back(i);
  } else {
    w.active = w.sparse_rows;
  }

  // K m, b'K b, m'K m and sum_i delta_i (K delta)_i, first of the stored
  // rows.
  const std::vector<double>& delta = in.delta;
  w.kmu.assign(n, 0.0);
  double mkm = 0.0, bkb = 0.0, diagonal_pair = 0.0;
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
  }
  trace[last] = stored - mkm;
  quad[last] = bkb;

  // A = (D S D) K m. An explicit kernel's K m is zero off its rows, and only
  // its rows of A are read; its diagonal pair weights take the rest from Q.
  w.Ak.assign(n, 0.0);
  if (grouped) {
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
  }
  double akk = 0.0;
  for (int i : w.active) akk += w.Ak[i] * w.kmu[i];
  self_pair += -2.0 * akk + mkm * mkm;
  // The diagonal pair weights are dpw_v - 2 m_v A_v + m_v^2 m'K m; dpw is
  // whole for a grouped kernel and holds only its stored part otherwise.
  if (grouped)
    for (int v = 0; v < n; ++v) w.dpw[v] += -2.0 * md[v] * w.Ak[v] + md[v] * md[v] * mkm;
  auto pair_weight = [&](int v) {
    return grouped ? w.dpw[v] : w.dpw[v] - 2.0 * md[v] * w.Ak[v] + md[v] * md[v] * mkm;
  };

  // P = R U on the rows K pairs, and P'K P for the burden and cross kernels.
  for (int i : w.active) p_row(d, in, i);
  auto P = [&](int i) { return in.P.data() + static_cast<std::size_t>(i) * B; };
  for (int i : w.sparse_rows)
    for (int64_t s = kp[i]; s < kp[i + 1]; ++s) {
      const double* p = P(kc[s]);
      for (int b = 0; b < B; ++b) {
        w.KP[static_cast<std::size_t>(i) * B + b] += p[b];
        w.KU[static_cast<std::size_t>(i) * B + b] += U(kc[s], b);
      }
    }
  if (grouped) {
    // C X for X = P and U from group sums, less the stored rows.
    auto sum_pu = [&](Grouping& p) {
      p.sums.assign(2 * static_cast<std::size_t>(p.n_groups) * B, 0.0);
      for (int i : w.active)
        for (int b = 0; b < B; ++b) {
          const std::size_t h = (2 * static_cast<std::size_t>(p.code[i])) * B + b;
          p.sums[h] += P(i)[b];
          p.sums[h + B] += U(i, b);
        }
    };
    sum_pu(outer);
    if (split) sum_pu(inner);
    for (int i : w.active)
      for (int b = 0; b < B; ++b) {
        const std::size_t at = static_cast<std::size_t>(i) * B + b,
                          h = (2 * static_cast<std::size_t>(outer.code[i])) * B + b;
        const std::size_t h2 = split ? (2 * static_cast<std::size_t>(inner.code[i])) * B + b : 0;
        const double own_p = split ? inner.sums[h2] : P(i)[b];
        const double own_u = split ? inner.sums[h2 + B] : U(i, b);
        w.KP[at] = (outer.sums[h] - own_p) - w.KP[at];
        w.KU[at] = (outer.sums[h + B] - own_u) - w.KU[at];
      }
  }
  // Every burden and cross form P'K P, U'K U and U'diag(degree) U in one
  // pass over the rows K pairs, each summed over them in order; KP and KU
  // are zero again after it, for the gene's next kernel.
  const int nc = static_cast<int>(d.cross_index.size()), nf = B + nc;
  w.forms.assign(3 * static_cast<std::size_t>(nf), 0.0);
  double* form_p = w.forms.data();
  double* form_u = form_p + nf;
  double* form_d = form_u + nf;
  for (int i : w.active) {
    const double* p = P(i);
    const double* u = in.U.data() + static_cast<std::size_t>(i) * B;
    double* kp_i = w.KP.data() + static_cast<std::size_t>(i) * B;
    double* ku_i = w.KU.data() + static_cast<std::size_t>(i) * B;
    const double deg = degree(i);
    for (int b = 0; b < B; ++b) {
      form_p[b] += p[b] * kp_i[b];
      form_u[b] += u[b] * ku_i[b];
      form_d[b] += deg * u[b] * u[b];
    }
    for (int c = 0; c < nc; ++c) {
      const int l = d.cross_left[c], r = d.cross_right[c];
      form_p[B + c] += p[l] * kp_i[r];
      form_u[B + c] += u[l] * ku_i[r];
      form_d[B + c] += deg * u[l] * u[r];
    }
    std::fill(kp_i, kp_i + B, 0.0);
    std::fill(ku_i, ku_i + B, 0.0);
  }
  const double scale = static_cast<double>(ordered);
  double* covar = pair + static_cast<std::size_t>(last) * width;
  for (int b = 0; b < B; ++b) {
    const int k = d.burden_index[b];
    covar[k] = form_p[b];
    numer[k] = form_u[b] / scale;
    denom[k] = form_d[b] / scale;
  }
  for (int c = 0; c < nc; ++c) {
    const int k = d.cross_index[c];
    covar[k] = 2.0 * form_p[B + c];
    numer[k] = 2.0 * form_u[B + c] / scale;
    denom[k] = 2.0 * form_d[B + c] / scale;
  }
  if (grouped) {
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

  // The diagonal kernel on the paired variants, c = 1[degree > 0].
  w.member.assign(n, 0.0);
  for (int i = 0; i < n; ++i) w.member[i] = w.degree[i] > 0 ? 1.0 : 0.0;
  const std::vector<double>& c = w.member;
  double* indep = pair;
  double member_mean2 = 0.0, member_dpw = 0.0, member_degree = 0.0;
  for (int i = 0; i < n; ++i) {
    if (c[i] == 0.0) continue;
    double diagonal = 0.0;
    for (int t = row_ptr[i]; t < row_ptr[i + 1]; ++t)
      if (col[t] == i) diagonal += val[t];
    trace[0] += diagonal - md[i] * md[i];
    quad[0] += beta[i] * beta[i];
    member_mean2 += md[i] * md[i];
    member_dpw += pair_weight(i);
    member_degree += degree(i);
    const double* p = P(i);
    for (int b = 0; b < B; ++b) indep[d.burden_index[b]] += p[b] * p[b];
    for (std::size_t x = 0; x < d.cross_index.size(); ++x)
      indep[d.cross_index[x]] += 2.0 * p[d.cross_left[x]] * p[d.cross_right[x]];
  }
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
                                 const int32_t* subgroup, std::vector<int64_t>& out_indptr,
                                 std::vector<int32_t>& out_indices) {
  const int64_t rows = gene_offset[n_genes];
  int64_t stored = pairs.offset(rows) - pairs.offset(0);
  if (minus != nullptr) stored += minus->offset(rows) - minus->offset(0);
  out_indptr.assign(static_cast<std::size_t>(rows) + 1, 0);
  out_indices.clear();
  out_indices.reserve(static_cast<std::size_t>(stored));
  std::vector<std::pair<int64_t, double>> entries;
  std::vector<int64_t> cursor;
  for (int g = 0; g < n_genes; ++g) {
    const int64_t off = gene_offset[g], n = gene_offset[g + 1] - off;
    const bool is_grouped = grouped != nullptr && grouped[g];
    // The gene's stored rows, and the rows it must leave empty.
    const KernelRows& kernel = is_grouped ? *minus : pairs;
    const KernelRows* empty = is_grouped ? &pairs : minus;
    const int misplaced = is_grouped ? kPairsInGroups : kOutsideGroups;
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
        if (is_grouped && (group[r] < 0 || group[off + column] != group[r] ||
                           (subgroup != nullptr && subgroup[r] >= 0 &&
                            subgroup[off + column] == subgroup[r])))
          return int{kOutsideGroups};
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
