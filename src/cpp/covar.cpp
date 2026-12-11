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
// summed by group, as sparse rows.
struct Grouping {
  const int32_t* code = nullptr;
  int n_groups = 0;
  std::vector<int> count, first, cursor, order, y_ptr, y_group, touched;
  std::vector<double> y_val, buffer, sums;
  std::vector<char> mark;

  bool member(int i) const { return code[i] >= 0; }
};

struct Scratch {
  std::vector<int> inv, row_ptr, col, touched, active, sparse_rows;
  std::vector<int64_t> degree;
  std::vector<double> val, md, U, W, P, KP, KU, kmu, Ak, dpw, left, right, row, member, aU;
  std::vector<char> mark;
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

void count_groups(Grouping& p, const int32_t* code, int n) {
  p.code = code;
  p.n_groups = 0;
  for (int i = 0; i < n; ++i) p.n_groups = std::max(p.n_groups, code[i] + 1);
  p.count.assign(p.n_groups, 0);
  for (int i = 0; i < n; ++i)
    if (code[i] >= 0) ++p.count[code[i]];
}

// The members in group order and Y = S A, once the gene's LD is aligned.
void group_rows(Grouping& p, int n, const Scratch& w) {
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
    for (int t = w.row_ptr[v]; t < w.row_ptr[v + 1]; ++t) {
      const int h = p.code[w.col[t]];
      if (h < 0) continue;
      if (!p.mark[h]) {
        p.mark[h] = 1;
        p.touched.push_back(h);
      }
      p.buffer[h] += w.val[t];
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

// sum_u <Y_u, sum_v Ks_uv Y_v> for the stored rows Ks: tr(A' S Ks S A).
double stored_square(Grouping& p, const Scratch& w, const int64_t* kp, const int32_t* kc) {
  double sum = 0.0;
  for (int u : w.sparse_rows) {
    for (int64_t s = kp[u]; s < kp[u + 1]; ++s) add_row(p, kc[s]);
    for (int e = p.y_ptr[u]; e < p.y_ptr[u + 1]; ++e) sum += p.y_val[e] * p.buffer[p.y_group[e]];
    for (int h : p.touched) {
      p.buffer[h] = 0.0;
      p.mark[h] = 0;
    }
    p.touched.clear();
  }
  return sum;
}

double row_square(const Grouping& p, int v) {
  double sum = 0.0;
  for (int e = p.y_ptr[v]; e < p.y_ptr[v + 1]; ++e) sum += p.y_val[e] * p.y_val[e];
  return sum;
}

void gene_moments(const CovarData& d, int g, Scratch& w) {
  const int B = d.n_burden, nd = d.n_diag, nb = d.n_base;
  const int added = d.with_indep ? 2 : 1, width = nb + added, last = added - 1;
  const int64_t off = d.gene_offset[g];
  const int n = static_cast<int>(d.gene_offset[g + 1] - off);
  double* pair = d.pair_trace + static_cast<std::size_t>(g) * added * width;
  double* trace = d.trace + static_cast<std::size_t>(g) * added;
  double* quad = d.quadform + static_cast<std::size_t>(g) * added;
  double* numer = d.numerator + static_cast<std::size_t>(g) * width;
  double* denom = d.denominator + static_cast<std::size_t>(g) * width;
  std::fill(pair, pair + added * width, 0.0);
  std::fill(trace, trace + added, 0.0);
  std::fill(quad, quad + added, 0.0);
  std::fill(numer, numer + width, 0.0);
  std::fill(denom, denom + width, 0.0);
  const int64_t* kp = d.kernel_indptr + off;
  const int32_t* kc = d.kernel_indices;
  // A grouped gene's K is C - (its stored rows) for C the outer grouping's
  // complete kernel or, split by an inner grouping that refines it with the
  // same members, the pairs of an outer group that are apart in the inner
  // one: C = A A' - A2 A2'. Every moment of C costs a pass over the LD.
  Grouping& outer = w.outer;
  Grouping& inner = w.inner;
  const bool grouped = d.kernel_minus != nullptr && d.kernel_minus[g];
  bool split = false;
  w.degree.assign(n, 0);
  if (grouped) {
    count_groups(outer, d.kernel_group + off, n);
    if (d.kernel_subgroup != nullptr) {
      count_groups(inner, d.kernel_subgroup + off, n);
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
  d.pair_counts[g] = ordered / 2;
  d.eligible[g] = ordered > 0;
  if (ordered == 0) return;

  align_gene(d.panel, g, n, off, w.inv, w.row_ptr, w.col, w.val, w.md);
  gather(d.burden, B, d.n_rows, n, off, w.U);
  gather(d.diag, nd, d.n_rows, n, off, w.W);
  const double* beta = d.beta + off;
  const std::vector<double>& md = w.md;
  auto U = [&](int i, int b) { return w.U[static_cast<std::size_t>(i) * B + b]; };
  auto W = [&](int i, int k) { return w.W[static_cast<std::size_t>(i) * nd + k]; };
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

  // K m, m'K m, the trace of K over the stored entries and b'K b, first of
  // the stored rows.
  w.kmu.assign(n, 0.0);
  double mkm = 0.0, stored = 0.0, bkb = 0.0;
  w.row.assign(n, 0.0);
  for (int i : w.sparse_rows) {
    double kb = 0.0;
    for (int64_t t = kp[i]; t < kp[i + 1]; ++t) {
      w.kmu[i] += md[kc[t]];
      kb += beta[kc[t]];
    }
    mkm += md[i] * w.kmu[i];
    bkb += beta[i] * kb;
    for (int t = w.row_ptr[i]; t < w.row_ptr[i + 1]; ++t) w.row[w.col[t]] += w.val[t];
    for (int64_t t = kp[i]; t < kp[i + 1]; ++t) stored += w.row[kc[t]];
    for (int t = w.row_ptr[i]; t < w.row_ptr[i + 1]; ++t) w.row[w.col[t]] = 0.0;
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
      for (int t = w.row_ptr[i]; t < w.row_ptr[i + 1]; ++t) {
        const int j = w.col[t];
        if (j != i && outer.code[j] == outer.code[i] && !(split && inner.code[j] == inner.code[i]))
          stored_c += w.val[t];
      }
    }
    mkm = mcm - mkm;
    bkb = bcb - bkb;
    stored = stored_c - stored;
  }
  trace[last] = stored - mkm;
  quad[last] = bkb;

  // tr(K R K R) and the diagonal pair weights sum_r (K R)_rv R_rv, from the
  // stored rows of K S and S K, then the rank-one corrections.
  w.Ak.assign(n, 0.0);
  for (int i = 0; i < n; ++i)
    for (int t = w.row_ptr[i]; t < w.row_ptr[i + 1]; ++t) w.Ak[i] += w.val[t] * w.kmu[w.col[t]];
  w.left.assign(n, 0.0);
  w.right.assign(n, 0.0);
  w.mark.assign(n, 0);
  w.dpw.assign(n, 0.0);
  double self_pair = 0.0;
  for (int r : w.sparse_rows) {
    w.touched.clear();
    for (int64_t s = kp[r]; s < kp[r + 1]; ++s) {
      const int j = kc[s];
      for (int t = w.row_ptr[j]; t < w.row_ptr[j + 1]; ++t) {
        const int v = w.col[t];
        if (!w.mark[v]) {
          w.mark[v] = 1;
          w.touched.push_back(v);
        }
        w.left[v] += w.val[t];
      }
    }
    for (int t = w.row_ptr[r]; t < w.row_ptr[r + 1]; ++t) {
      const int j = w.col[t];
      for (int64_t s = kp[j]; s < kp[j + 1]; ++s) w.right[kc[s]] += w.val[t];
    }
    for (int v : w.touched) self_pair += w.left[v] * w.right[v];
    for (int t = w.row_ptr[r]; t < w.row_ptr[r + 1]; ++t) w.dpw[w.col[t]] += w.left[w.col[t]] * w.val[t];
    for (int v : w.touched) {
      w.left[v] = 0.0;
      w.mark[v] = 0;
    }
    for (int t = w.row_ptr[r]; t < w.row_ptr[r + 1]; ++t) {
      const int j = w.col[t];
      for (int64_t s = kp[j]; s < kp[j + 1]; ++s) w.right[kc[s]] = 0.0;
    }
  }
  if (grouped) {
    // With X = diag(x): tr(C S C S) = |A'S A|^2 - 2 sum_i x_i |Y_i|^2 +
    // sum_ij x_i x_j S_ij^2, or split |A'S A|^2 - 2 |A'S A2|^2 +
    // |A2'S A2|^2; tr(C S Ks S) = tr(A'S Ks S A) - sum_i x_i (S Ks S)_ii,
    // or split tr(A'S Ks S A) - tr(A2'S Ks S A2); and (S C S)_vv = |Y_v|^2 -
    // sum_i x_i S_vi^2, or split |Y_v|^2 - |Y2_v|^2.
    group_rows(outer, n, w);
    double ccss = group_square(outer, outer), cskss = stored_square(outer, w, kp, kc);
    if (split) {
      group_rows(inner, n, w);
      ccss += -2.0 * group_square(outer, inner) + group_square(inner, inner);
      cskss -= stored_square(inner, w, kp, kc);
    } else {
      for (int i : w.active) {
        double xs = 0.0;
        for (int t = w.row_ptr[i]; t < w.row_ptr[i + 1]; ++t)
          if (outer.member(w.col[t])) xs += w.val[t] * w.val[t];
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
        for (int t = w.row_ptr[v]; t < w.row_ptr[v + 1]; ++t)
          if (outer.member(w.col[t])) scs -= w.val[t] * w.val[t];
      }
      w.dpw[v] = scs - w.dpw[v];
    }
  }
  double akk = 0.0;
  for (int i : w.active) akk += w.Ak[i] * w.kmu[i];
  self_pair += -2.0 * akk + mkm * mkm;
  for (int v = 0; v < n; ++v) w.dpw[v] += -2.0 * md[v] * w.Ak[v] + md[v] * md[v] * mkm;

  // P = R U, and P'K P for the burden and cross kernels.
  w.aU.assign(B, 0.0);
  for (int i = 0; i < n; ++i)
    for (int b = 0; b < B; ++b) w.aU[b] += md[i] * U(i, b);
  w.P.assign(static_cast<std::size_t>(n) * B, 0.0);
  for (int i : w.active) {
    double* p = w.P.data() + static_cast<std::size_t>(i) * B;
    for (int t = w.row_ptr[i]; t < w.row_ptr[i + 1]; ++t)
      for (int b = 0; b < B; ++b) p[b] += w.val[t] * U(w.col[t], b);
    for (int b = 0; b < B; ++b) p[b] -= md[i] * w.aU[b];
  }
  w.KP.assign(static_cast<std::size_t>(n) * B, 0.0);
  w.KU.assign(static_cast<std::size_t>(n) * B, 0.0);
  for (int i : w.sparse_rows)
    for (int64_t s = kp[i]; s < kp[i + 1]; ++s)
      for (int b = 0; b < B; ++b) {
        w.KP[static_cast<std::size_t>(i) * B + b] += w.P[static_cast<std::size_t>(kc[s]) * B + b];
        w.KU[static_cast<std::size_t>(i) * B + b] += U(kc[s], b);
      }
  if (grouped) {
    // C X for X = P and U from group sums, less the stored rows.
    auto sum_pu = [&](Grouping& p) {
      p.sums.assign(2 * static_cast<std::size_t>(p.n_groups) * B, 0.0);
      for (int i : w.active)
        for (int b = 0; b < B; ++b) {
          const std::size_t h = (2 * static_cast<std::size_t>(p.code[i])) * B + b;
          p.sums[h] += w.P[static_cast<std::size_t>(i) * B + b];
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
        const double own_p = split ? inner.sums[h2] : w.P[at];
        const double own_u = split ? inner.sums[h2 + B] : U(i, b);
        w.KP[at] = (outer.sums[h] - own_p) - w.KP[at];
        w.KU[at] = (outer.sums[h + B] - own_u) - w.KU[at];
      }
  }
  auto form = [&](const std::vector<double>& X, const std::vector<double>& KX, int a, int b) {
    double sum = 0.0;
    for (int i : w.active)
      sum += X[static_cast<std::size_t>(i) * B + a] * KX[static_cast<std::size_t>(i) * B + b];
    return sum;
  };
  auto degree_form = [&](int a, int b) {
    double sum = 0.0;
    for (int i : w.active) sum += degree(i) * U(i, a) * U(i, b);
    return sum;
  };
  const double scale = static_cast<double>(ordered);
  double* covar = pair + static_cast<std::size_t>(last) * width;
  for (int b = 0; b < B; ++b) {
    const int k = d.burden_index[b];
    covar[k] = form(w.P, w.KP, b, b);
    numer[k] = form(w.U, w.KU, b, b) / scale;
    denom[k] = degree_form(b, b) / scale;
  }
  for (std::size_t c = 0; c < d.cross_index.size(); ++c) {
    const int k = d.cross_index[c], l = d.cross_left[c], r = d.cross_right[c];
    covar[k] = 2.0 * form(w.P, w.KP, l, r);
    numer[k] = 2.0 * form(w.U, w.KU, l, r) / scale;
    denom[k] = 2.0 * degree_form(l, r) / scale;
  }
  for (int k = 0; k < nd; ++k) {
    double sum = 0.0;
    for (int v = 0; v < n; ++v) sum += W(v, k) * w.dpw[v];
    covar[d.diag_index[k]] = sum;
  }
  covar[width - 1] = self_pair;
  for (std::size_t q = 0; q < d.independent_index.size(); ++q) {
    double sum = 0.0;
    for (int i : w.active) sum += degree(i) * W(i, d.independent_column[q]);
    denom[d.independent_index[q]] = sum / scale;
  }
  numer[width - 1] = 1.0;
  if (!d.with_indep) return;

  // The diagonal kernel on the paired variants, c = 1[degree > 0].
  w.member.assign(n, 0.0);
  for (int i = 0; i < n; ++i) w.member[i] = w.degree[i] > 0 ? 1.0 : 0.0;
  const std::vector<double>& c = w.member;
  double* indep = pair;
  double member_mean2 = 0.0, member_dpw = 0.0, member_degree = 0.0;
  for (int i = 0; i < n; ++i) {
    if (c[i] == 0.0) continue;
    double diagonal = 0.0;
    for (int t = w.row_ptr[i]; t < w.row_ptr[i + 1]; ++t)
      if (w.col[t] == i) diagonal += w.val[t];
    trace[0] += diagonal - md[i] * md[i];
    quad[0] += beta[i] * beta[i];
    member_mean2 += md[i] * md[i];
    member_dpw += w.dpw[i];
    member_degree += degree(i);
    const double* p = w.P.data() + static_cast<std::size_t>(i) * B;
    for (int b = 0; b < B; ++b) indep[d.burden_index[b]] += p[b] * p[b];
    for (std::size_t x = 0; x < d.cross_index.size(); ++x)
      indep[d.cross_index[x]] += 2.0 * p[d.cross_left[x]] * p[d.cross_right[x]];
  }
  // sum_uv c_u R_uv^2 x_v for x each diagonal column and c itself.
  std::vector<double> squared(nd + 1, 0.0), crossed(nd + 1, 0.0), weighted(nd + 1, 0.0);
  for (int v = 0; v < n; ++v) {
    for (int k = 0; k < nd; ++k) weighted[k] += W(v, k) * md[v] * md[v];
    weighted[nd] += c[v] * md[v] * md[v];
  }
  for (int u = 0; u < n; ++u) {
    if (c[u] == 0.0) continue;
    for (int t = w.row_ptr[u]; t < w.row_ptr[u + 1]; ++t) {
      const int v = w.col[t];
      const double a = w.val[t], a2 = a * a, am = md[u] * a * md[v];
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
  Scratch scratch;
  for (int g = 0; g < data.n_genes; ++g) gene_moments(data, g, scratch);
}

KernelCheck covar_kernel_pattern(int n_genes, const int64_t* gene_offset,
                                 const KernelRows* kernels, const uint8_t* support,
                                 const uint8_t* minus, const int32_t* group,
                                 const int32_t* subgroup, std::vector<int64_t>& out_indptr,
                                 std::vector<int32_t>& out_indices) {
  const int64_t rows = gene_offset[n_genes];
  int64_t stored = 0;
  for (int g = 0; g < n_genes; ++g)
    stored += kernels[g].offset(gene_offset[g + 1] - gene_offset[g]);
  out_indptr.assign(static_cast<std::size_t>(rows) + 1, 0);
  out_indices.clear();
  out_indices.reserve(static_cast<std::size_t>(stored));
  std::vector<std::pair<int64_t, double>> entries;
  std::vector<int64_t> cursor;
  for (int g = 0; g < n_genes; ++g) {
    const KernelRows& kernel = kernels[g];
    const int64_t off = gene_offset[g], n = gene_offset[g + 1] - off;
    const bool grouped = minus != nullptr && minus[g];
    for (int64_t i = 0; i < n; ++i) {
      const int64_t r = off + i, begin = kernel.offset(i), end = kernel.offset(i + 1);
      if (grouped && group[r] >= 0 && !support[r]) return {kOutsideSupport, r};
      auto accept = [&](int64_t column, double value) {
        if (value == 0.0) return int{kKernelValid};
        if (!std::isfinite(value)) return int{kNotFinite};
        if (value < 0.0) return int{kNegative};
        if (value != 1.0) return int{kNotBinary};
        if (column == i) return int{kOnDiagonal};
        if (!support[r]) return int{kOutsideSupport};
        if (grouped && (group[r] < 0 || group[off + column] != group[r] ||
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
        const int64_t column = kernel.column(t);
        if (column < 0 || column >= n) return {kOutsideGene, r};
        canonical = canonical && column > previous;
        previous = column;
      }
      if (canonical) {
        for (int64_t t = begin; t < end; ++t)
          if (const int failure = accept(kernel.column(t), kernel.data[t])) return {failure, r};
      } else {
        entries.clear();
        for (int64_t t = begin; t < end; ++t) entries.emplace_back(kernel.column(t), kernel.data[t]);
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
