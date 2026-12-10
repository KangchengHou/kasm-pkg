#include "sweep.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

#include "linalg.hpp"

namespace kasm {
namespace {

// Design-column pairs whose blocks some target reads: base with base, base
// with one extension, and an extension with itself. Pairs are stored once
// (a <= b); since R is symmetric, C_ba[e, f] = C_ab[f, e], so a transposed
// request reads the transposed partition key.
struct PairTable {
  int n = 0;
  std::vector<int> id;  // n * n, -1 when no target reads the pair
  std::vector<int> left, right;
  // Pairs are numbered row by row, so row a holds the consecutive ids
  // row_pid[a] .. row_pid[a] + row_len[a] - 1 for b = a, a + 1, ...
  std::vector<int> row_pid, row_len;

  PairTable(int n_cols, const int32_t* owner)
      : n(n_cols), id(static_cast<std::size_t>(n_cols) * n_cols, -1), row_pid(n_cols), row_len(n_cols) {
    for (int a = 0; a < n; ++a) {
      row_pid[a] = static_cast<int>(left.size());
      for (int b = a; b < n; ++b)
        if (owner[a] < 0 || owner[b] < 0 || owner[a] == owner[b]) {
          // Extension columns follow the base, grouped by extension, so each
          // row's pairs are a run of consecutive columns.
          if (b != a + row_len[a]) throw std::invalid_argument("design columns must be grouped by owner");
          id[static_cast<std::size_t>(a) * n + b] = id[static_cast<std::size_t>(b) * n + a] =
              static_cast<int>(left.size());
          left.push_back(a);
          right.push_back(b);
          ++row_len[a];
        }
    }
  }
  int operator()(int a, int b) const { return id[static_cast<std::size_t>(a) * n + b]; }
  int size() const { return static_cast<int>(left.size()); }
};

// Per target: the kernel of each low-rank design-column pair (both orders),
// the heritable diagonal kernels, and the design columns the target reads.
struct TargetIndex {
  std::vector<int> kernel_of;  // n_cols * n_cols, -1 for none
  std::vector<int> heritable_diagonal;
  std::vector<char> column;

  TargetIndex(const SweepKernels& K, int n_cols)
      : kernel_of(static_cast<std::size_t>(n_cols) * n_cols, -1), column(n_cols, 0) {
    for (int k = 0; k < K.K; ++k) {
      if (K.kind[k] == 1) heritable_diagonal.push_back(k);
      if (K.kind[k] != 0) continue;
      int& forward = kernel_of[static_cast<std::size_t>(K.p[k]) * n_cols + K.q[k]];
      if (forward >= 0) throw std::invalid_argument("two kernels share one design-column pair");
      forward = k;
      kernel_of[static_cast<std::size_t>(K.q[k]) * n_cols + K.p[k]] = k;
      column[K.p[k]] = column[K.q[k]] = 1;
    }
  }
};

struct Scratch {
  std::vector<int> inv, row_ptr, col, nz_ptr, nz, key_of, key_e, key_f, key_t, slots, read;
  std::vector<double> val, md, a, A, X, G, scores, colbeta, M, P1, P2, w2, corr, trace_d, quad_d,
      s, t, rdiag, full, U, W;
  std::vector<char> diag_key;
};

class GeneSweep {
 public:
  GeneSweep(const SweepData& data, std::vector<SweepTarget>& targets, bool trace_only)
      : d_(data), targets_(targets), trace_only_(trace_only), pairs_(data.n_cols, data.owner) {
    for (const SweepTarget& target : targets_) index_.emplace_back(target.kernels, data.n_cols);
  }

  void run(int g, Scratch& w) const {
    const int n = static_cast<int>(d_.gene_offset[g + 1] - d_.gene_offset[g]);
    const int64_t off = d_.gene_offset[g];
    const int nc = d_.n_cols, nd = d_.n_diag, np = pairs_.size();
    align(g, n, off, w);

    // Partitions and nonzero design columns of each variant.
    int E = 1;
    if (d_.partition)
      for (int i = 0; i < n; ++i) E = std::max(E, d_.partition[off + i] + 1);
    auto part = [&](int i) { return d_.partition ? d_.partition[off + i] : 0; };
    // The gene's design and diagonal weights, variant-major.
    gather(d_.design, nc, n, off, w.U);
    gather(d_.diag, nd, n, off, w.W);
    w.nz_ptr.assign(n + 1, 0);
    w.nz.clear();
    for (int i = 0; i < n; ++i) {
      const double* u = w.U.data() + static_cast<std::size_t>(i) * nc;
      for (int c = 0; c < nc; ++c)
        if (u[c] != 0.0) w.nz.push_back(c);
      w.nz_ptr[i + 1] = static_cast<int>(w.nz.size());
    }
    auto U = [&](int i, int c) { return w.U[static_cast<std::size_t>(i) * nc + c]; };

    // a[c][e] = sum over partition e of m_i U_ic.
    w.a.assign(static_cast<std::size_t>(nc) * E, 0.0);
    for (int i = 0; i < n; ++i) {
      const int e = part(i);
      for (int t = w.nz_ptr[i]; t < w.nz_ptr[i + 1]; ++t) {
        const int c = w.nz[t];
        w.a[static_cast<std::size_t>(c) * E + e] += w.md[i] * U(i, c);
      }
    }
    // Partition keys linked by S, each with its transpose.
    w.key_of.assign(static_cast<std::size_t>(E) * E, -1);
    w.key_e.clear();
    w.key_f.clear();
    auto add_key = [&](int e, int f) {
      int& k = w.key_of[static_cast<std::size_t>(e) * E + f];
      if (k < 0) {
        k = static_cast<int>(w.key_e.size());
        w.key_e.push_back(e);
        w.key_f.push_back(f);
      }
    };
    for (int i = 0; i < n; ++i)
      for (int t = w.row_ptr[i]; t < w.row_ptr[i + 1]; ++t) {
        add_key(part(i), part(w.col[t]));
        add_key(part(w.col[t]), part(i));
      }
    const int nk = static_cast<int>(w.key_e.size());
    w.key_t.resize(nk);
    for (int k = 0; k < nk; ++k) w.key_t[k] = w.key_of[static_cast<std::size_t>(w.key_f[k]) * E + w.key_e[k]];
    w.diag_key.assign(E, 0);
    for (int k = 0; k < nk; ++k)
      if (w.key_e[k] == w.key_f[k]) w.diag_key[w.key_e[k]] = 1;

    // X[pair][key] = U_a,e' (D S D) U_b,f over stored entries.
    w.X.assign(static_cast<std::size_t>(np) * nk, 0.0);
    for (int i = 0; i < n; ++i) {
      const int ei = part(i);
      for (int t = w.row_ptr[i]; t < w.row_ptr[i + 1]; ++t) {
        const int j = w.col[t], ej = part(j);
        const double r = w.val[t];
        const int k = w.key_of[static_cast<std::size_t>(ei) * E + ej];
        // Only a <= b: the symmetric entry (j, i) supplies the transpose.
        for (int x = w.nz_ptr[i]; x < w.nz_ptr[i + 1]; ++x) {
          const int ca = w.nz[x];
          const double left = U(i, ca) * r;
          for (int y = w.nz_ptr[j]; y < w.nz_ptr[j + 1]; ++y) {
            const int cb = w.nz[y];
            if (cb < ca) continue;
            const int pid = pairs_(ca, cb);
            if (pid < 0) continue;
            w.X[static_cast<std::size_t>(pid) * nk + k] += left * U(j, cb);
          }
        }
      }
    }
    // abar = U' m, and the gram G = U' R U before the rank-one part is spread
    // over partition blocks.
    w.G.resize(np);
    {
      std::vector<double>& abar = w.s;
      abar.assign(nc, 0.0);
      for (int i = 0; i < n; ++i)
        for (int t = w.nz_ptr[i]; t < w.nz_ptr[i + 1]; ++t) abar[w.nz[t]] += w.md[i] * U(i, w.nz[t]);
      for (int pid = 0; pid < np; ++pid) {
        const double* x = w.X.data() + static_cast<std::size_t>(pid) * nk;
        double sum = 0.0;
        for (int k = 0; k < nk; ++k) sum += x[k];
        w.G[pid] = sum - abar[pairs_.left[pid]] * abar[pairs_.right[pid]];
      }
    }
    // C = X - a a' on stored keys; A = sum_e a_e a_e'.
    w.A.resize(np);
    for (int pid = 0; pid < np; ++pid) {
      const double* aa = w.a.data() + static_cast<std::size_t>(pairs_.left[pid]) * E;
      const double* ab = w.a.data() + static_cast<std::size_t>(pairs_.right[pid]) * E;
      double* x = w.X.data() + static_cast<std::size_t>(pid) * nk;
      for (int k = 0; k < nk; ++k) x[k] -= aa[w.key_e[k]] * ab[w.key_f[k]];
      double sum = 0.0;
      for (int e = 0; e < E; ++e) sum += aa[e] * ab[e];
      w.A[pid] = sum;
    }

    // Per-partition burden scores and the plain burden betas.
    w.scores.assign(static_cast<std::size_t>(nc) * E, 0.0);
    w.colbeta.assign(nc, 0.0);
    for (int i = 0; i < n; ++i) {
      const double b = d_.beta[off + i];
      for (int t = w.nz_ptr[i]; t < w.nz_ptr[i + 1]; ++t) {
        const int c = w.nz[t];
        w.scores[static_cast<std::size_t>(c) * E + part(i)] += U(i, c) * b;
        w.colbeta[c] += U(i, c) * b;
      }
    }

    // Diagonal kernels: traces, quadratic forms, diagonal pairs and the
    // diagonal/low-rank cross moments M[d][pair] = sum_i W_id P_ia P_ib with
    // P = R U per partition.
    w.trace_d.assign(nd, 0.0);
    w.quad_d.assign(nd, 0.0);
    w.rdiag.resize(n);
    for (int i = 0; i < n; ++i) {
      double diagonal = 0.0;
      for (int t = w.row_ptr[i]; t < w.row_ptr[i + 1]; ++t)
        if (w.col[t] == i) diagonal += w.val[t];
      w.rdiag[i] = diagonal - w.md[i] * w.md[i];
      if (d_.r_diag) d_.r_diag[off + i] = w.rdiag[i];
      const double* wi = w.W.data() + static_cast<std::size_t>(i) * nd;
      const double b = d_.beta[off + i];
      for (int dd = 0; dd < nd; ++dd) {
        w.trace_d[dd] += wi[dd] * w.rdiag[i];
        w.quad_d[dd] += wi[dd] * (b * b);
      }
    }
    if (!trace_only_) diagonal_moments(n, off, E, w, part, U);
    if (d_.total_het) {
      double sum = 0.0;
      for (int i = 0; i < n; ++i) sum += d_.scale[off + i] * d_.scale[off + i];
      d_.total_het[g] = sum;
    }
    for (std::size_t t = 0; t < targets_.size(); ++t)
      write(targets_[t], index_[t], g, n, off, E, nk, w);
  }

 private:
  // Rows [off, off + n) of a column-major (columns x n_rows) array, variant-major.
  void gather(const double* source, int columns, int n, int64_t off, std::vector<double>& out) const {
    out.resize(static_cast<std::size_t>(n) * columns);
    for (int c = 0; c < columns; ++c) {
      const double* column = source + static_cast<std::size_t>(c) * d_.n_rows + off;
      for (int i = 0; i < n; ++i) out[static_cast<std::size_t>(i) * columns + c] = column[i];
    }
  }

  // Aligned, scaled sparse rows of D S D and the scaled mean m = D v.
  void align(int g, int n, int64_t off, Scratch& w) const {
    const int64_t r0 = d_.row_offset[g];
    const int n_panel = static_cast<int>(d_.row_offset[g + 1] - r0);
    w.inv.assign(n_panel, -1);
    for (int i = 0; i < n; ++i)
      if (d_.located[off + i] >= 0) w.inv[d_.located[off + i]] = i;
    w.row_ptr.assign(n + 1, 0);
    w.col.clear();
    w.val.clear();
    w.md.assign(n, 0.0);
    const int32_t* indptr = d_.indptr + d_.indptr_offset[g];
    const int64_t nnz0 = d_.nnz_offset[g];
    for (int i = 0; i < n; ++i) {
      const double di = d_.scale[off + i];
      const int r = d_.located[off + i];
      if (r < 0) {
        w.col.push_back(i);
        w.val.push_back(1.0 * (di * di));
      } else {
        for (int t = indptr[r]; t < indptr[r + 1]; ++t) {
          const int j = w.inv[d_.indices[nnz0 + t]];
          if (j < 0) continue;
          w.col.push_back(j);
          w.val.push_back(d_.data[nnz0 + t] * (di * d_.scale[off + j]));
        }
        w.md[i] = di * d_.mean[r0 + r];
      }
      w.row_ptr[i + 1] = static_cast<int>(w.col.size());
    }
  }

  template <class Part, class Design>
  void diagonal_moments(int n, int64_t off, int E, Scratch& w, Part part, Design U) const {
    const int nc = d_.n_cols, nd = d_.n_diag, np = pairs_.size();
    w.M.assign(static_cast<std::size_t>(nd) * np, 0.0);
    w.P1.assign(static_cast<std::size_t>(nd) * nd, 0.0);
    w.P2.assign(static_cast<std::size_t>(nd) * nd, 0.0);
    w.w2.assign(nd, 0.0);
    w.corr.assign(static_cast<std::size_t>(nd) * E, 0.0);
    const int* left = pairs_.left.data();
    const int* right = pairs_.right.data();
    for (int i = 0; i < n; ++i) {
      const double* wi = w.W.data() + static_cast<std::size_t>(i) * nd;
      const double mi = w.md[i];
      // Diagonal pairs: W' (R o R) W with R = DSD - m m'.
      for (int t = w.row_ptr[i]; t < w.row_ptr[i + 1]; ++t) {
        const int j = w.col[t];
        const double r = w.val[t];
        const double* wj = w.W.data() + static_cast<std::size_t>(j) * nd;
        for (int d1 = 0; d1 < nd; ++d1) {
          if (wi[d1] == 0.0) continue;
          for (int d2 = 0; d2 < nd; ++d2) {
            w.P1[d1 * nd + d2] += wi[d1] * wj[d2] * (r * r);
            w.P2[d1 * nd + d2] += (wi[d1] * mi) * (wj[d2] * w.md[j]) * r;
          }
        }
      }
      for (int dd = 0; dd < nd; ++dd) w.w2[dd] += wi[dd] * (mi * mi);
      bool any = false;
      for (int dd = 0; dd < nd; ++dd) any |= wi[dd] != 0.0;
      if (!any) continue;
      // s[f] = sum over neighbours j in partition f of r_ij U_j.
      w.slots.clear();
      w.s.clear();
      for (int t = w.row_ptr[i]; t < w.row_ptr[i + 1]; ++t) {
        const int j = w.col[t], f = part(j);
        int slot = 0;
        while (slot < static_cast<int>(w.slots.size()) && w.slots[slot] != f) ++slot;
        if (slot == static_cast<int>(w.slots.size())) {
          w.slots.push_back(f);
          w.s.resize(w.s.size() + nc, 0.0);
        }
        double* s = w.s.data() + static_cast<std::size_t>(slot) * nc;
        for (int y = w.nz_ptr[j]; y < w.nz_ptr[j + 1]; ++y) s[w.nz[y]] += w.val[t] * U(j, w.nz[y]);
      }
      w.t.resize(nc);
      for (int slot = 0; slot < static_cast<int>(w.slots.size()); ++slot) {
        const int f = w.slots[slot];
        const double* s = w.s.data() + static_cast<std::size_t>(slot) * nc;
        for (int c = 0; c < nc; ++c) w.t[c] = s[c] - mi * w.a[static_cast<std::size_t>(c) * E + f];
        const double* tv = w.t.data();
        for (int dd = 0; dd < nd; ++dd) {
          const double weight = wi[dd];
          if (weight == 0.0) continue;
          double* m = w.M.data() + static_cast<std::size_t>(dd) * np;
          accumulate_products(m, tv, pairs_, weight);
          w.corr[static_cast<std::size_t>(dd) * E + f] += weight * (mi * mi);
        }
      }
    }
    // Partitions without a stored neighbour carry only the rank-one part.
    for (int dd = 0; dd < nd; ++dd) {
      double* m = w.M.data() + static_cast<std::size_t>(dd) * np;
      const double* corr = w.corr.data() + static_cast<std::size_t>(dd) * E;
      for (int pid = 0; pid < np; ++pid) {
        const double* aa = w.a.data() + static_cast<std::size_t>(left[pid]) * E;
        const double* ab = w.a.data() + static_cast<std::size_t>(right[pid]) * E;
        double seen = 0.0;
        for (int e = 0; e < E; ++e) seen += corr[e] * (aa[e] * ab[e]);
        m[pid] += w.w2[dd] * w.A[pid] - seen;
      }
    }
  }

  // m[pair(a, b)] += weight t_a t_b over every pair, one row's run at a time.
  KASM_HOT static void accumulate_products(double* m, const double* t, const PairTable& pairs,
                                           double weight) {
    for (int a = 0; a < pairs.n; ++a) {
      const int len = pairs.row_len[a];
      double* row = m + pairs.row_pid[a];
      const double ta = t[a];
      const double* tb = t + a;
#pragma omp simd
      for (int k = 0; k < len; ++k) row[k] += weight * (ta * tb[k]);
    }
  }

  // sum over all partition pairs of C_ab[e, f] C_cd[e, f].
  double frob(int a, int b, int c, int dcol, int E, int nk, const Scratch& w) const {
    const int p1 = pairs_(a, b), p2 = pairs_(c, dcol);
    const double* x1 = w.X.data() + static_cast<std::size_t>(p1) * nk;
    const double* x2 = w.X.data() + static_cast<std::size_t>(p2) * nk;
    const bool t1 = a > b, t2 = c > dcol;
    double sum = 0.0;
    if (t1 == t2) {
      for (int k = 0; k < nk; ++k) sum += x1[k] * x2[k];
    } else {
      // Exactly one block is read transposed: pair key k with its transpose.
      const int* kt = w.key_t.data();
      if (t1)
        for (int k = 0; k < nk; ++k) sum += x1[kt[k]] * x2[k];
      else
        for (int k = 0; k < nk; ++k) sum += x1[k] * x2[kt[k]];
    }
    if (nk < E * E) {
      // Unlinked partition pairs hold only a_a[e] a_b[f].
      const double* aa = w.a.data() + static_cast<std::size_t>(a) * E;
      const double* ab = w.a.data() + static_cast<std::size_t>(b) * E;
      const double* ac = w.a.data() + static_cast<std::size_t>(c) * E;
      const double* ad = w.a.data() + static_cast<std::size_t>(dcol) * E;
      double linked = 0.0;
      for (int k = 0; k < nk; ++k)
        linked += (aa[w.key_e[k]] * ac[w.key_e[k]]) * (ab[w.key_f[k]] * ad[w.key_f[k]]);
      sum += w.A[pairs_(a, c)] * w.A[pairs_(b, dcol)] - linked;
    }
    return sum;
  }

  double low_rank_trace(int p, int q, int E, int nk, const Scratch& w) const {
    const double* x = w.X.data() + static_cast<std::size_t>(pairs_(p, q)) * nk;
    double sum = 0.0;
    for (int k = 0; k < nk; ++k)
      if (w.key_e[k] == w.key_f[k]) sum += x[k];
    const double* ap = w.a.data() + static_cast<std::size_t>(p) * E;
    const double* aq = w.a.data() + static_cast<std::size_t>(q) * E;
    for (int e = 0; e < E; ++e)
      if (!w.diag_key[e]) sum -= ap[e] * aq[e];
    return sum;
  }

  double pair_value(const SweepKernels& K, int k1, int k2, int E, int nk, const Scratch& w) const {
    const int kind1 = K.kind[k1], kind2 = K.kind[k2];
    const int nd = d_.n_diag, np = pairs_.size();
    if (kind1 == 0 && kind2 == 0) {
      const int p1 = K.p[k1], q1 = K.q[k1], p2 = K.p[k2], q2 = K.q[k2];
      return K.c[k1] * K.c[k2] / 2 *
             (frob(p1, p2, q1, q2, E, nk, w) + frob(p1, q2, q1, p2, E, nk, w));
    }
    if (kind1 != 0 && kind2 != 0) {
      const int d1 = K.p[k1], d2 = K.p[k2];
      const double outer = w.w2[d1] * w.w2[d2];
      return w.P1[d1 * nd + d2] - 2.0 * w.P2[d1 * nd + d2] + outer;
    }
    const int low = kind1 == 0 ? k1 : k2, diag = kind1 == 0 ? k2 : k1;
    return K.c[low] * w.M[static_cast<std::size_t>(K.p[diag]) * np + pairs_(K.p[low], K.q[low])];
  }

  double trace_value(const SweepKernels& K, int k, int E, int nk, const Scratch& w) const {
    if (K.kind[k] != 0) return w.trace_d[K.p[k]];
    return K.c[k] * low_rank_trace(K.p[k], K.q[k], E, nk, w);
  }

  double quad_value(const SweepKernels& K, int k, int E, const Scratch& w) const {
    if (K.kind[k] != 0) return w.quad_d[K.p[k]];
    const double* sp = w.scores.data() + static_cast<std::size_t>(K.p[k]) * E;
    const double* sq = w.scores.data() + static_cast<std::size_t>(K.q[k]) * E;
    double sum = 0.0;
    for (int e = 0; e < E; ++e) sum += sp[e] * sq[e];
    return K.c[k] * sum;
  }

  void write(SweepTarget& target, const TargetIndex& index, int g, int n, int64_t off, int E,
             int nk, Scratch& w) const {
    const SweepKernels& K = target.kernels;
    const bool base = target.rows.empty();
    const int n_rows = base ? K.K : static_cast<int>(target.rows.size());
    auto row_kernel = [&](int r) { return base ? r : target.rows[r]; };
    if (target.trace) {
      double* out = target.trace + static_cast<std::size_t>(g) * n_rows;
      for (int r = 0; r < n_rows; ++r) out[r] = trace_value(K, row_kernel(r), E, nk, w);
    }
    if (!trace_only_) {
      if (target.quad) {
        double* out = target.quad + static_cast<std::size_t>(g) * n_rows;
        for (int r = 0; r < n_rows; ++r) out[r] = quad_value(K, row_kernel(r), E, w);
      }
      if (target.pair && base) {
        double* out = target.pair + static_cast<std::size_t>(g) * (K.K * (K.K + 1) / 2);
        for (int k1 = 0; k1 < K.K; ++k1)
          for (int k2 = k1; k2 < K.K; ++k2) *out++ = pair_value(K, k1, k2, E, nk, w);
      } else if (target.pair) {
        const int n_columns = static_cast<int>(target.columns.size());
        double* out = target.pair + static_cast<std::size_t>(g) * n_rows * n_columns;
        for (int r = 0; r < n_rows; ++r)
          for (int col = 0; col < n_columns; ++col)
            *out++ = pair_value(K, target.rows[r], target.columns[col], E, nk, w);
      }
      const int B = static_cast<int>(target.burden.size());
      if (target.gram && base) {
        double* out = target.gram + static_cast<std::size_t>(g) * (B * (B + 1) / 2);
        for (int i = 0; i < B; ++i)
          for (int j = i; j < B; ++j) *out++ = w.G[pairs_(target.burden[i], target.burden[j])];
      } else if (target.gram) {
        const int nb = static_cast<int>(target.new_burden.size());
        double* out = target.gram + static_cast<std::size_t>(g) * nb * B;
        for (int i = 0; i < nb; ++i)
          for (int j = 0; j < B; ++j)
            *out++ = w.G[pairs_(target.burden[target.new_burden[i]], target.burden[j])];
      }
      if (target.beta) {
        const int nb = base ? B : static_cast<int>(target.new_burden.size());
        double* out = target.beta + static_cast<std::size_t>(g) * nb;
        for (int i = 0; i < nb; ++i)
          out[i] = w.colbeta[target.burden[base ? i : target.new_burden[i]]];
      }
    }
    if (target.annotation >= 0) attribution(target, index, g, n, off, w);
  }

  // Diagonal-attribution weights: sum_i d_i^2 (annotated: times the
  // annotation) of each heritable kernel's diagonal. A low-rank kernel's
  // diagonal c U_p U_q is nonzero only where both design columns are, so each
  // variant visits pairs of its nonzero columns that the target reads.
  void attribution(SweepTarget& target, const TargetIndex& index, int g, int n, int64_t off,
                   Scratch& w) const {
    const SweepKernels& K = target.kernels;
    double* total = target.total_weights + static_cast<std::size_t>(g) * K.K;
    double* annotated = target.annot_weights + static_cast<std::size_t>(g) * K.K;
    std::fill(total, total + K.K, 0.0);
    std::fill(annotated, annotated + K.K, 0.0);
    double het = 0.0;
    const int nc = d_.n_cols, nd = d_.n_diag;
    const double* annotation =
        d_.annotation + static_cast<std::size_t>(target.annotation) * d_.n_rows + off;
    for (int i = 0; i < n; ++i) {
      const double d2 = d_.scale[off + i] * d_.scale[off + i];
      const double ann = annotation[i];
      const double weighted = d2 * ann;
      het += ann * d2;
      const double* u = w.U.data() + static_cast<std::size_t>(i) * nc;
      w.read.clear();
      for (int t = w.nz_ptr[i]; t < w.nz_ptr[i + 1]; ++t)
        if (index.column[w.nz[t]]) w.read.push_back(w.nz[t]);
      const int nr = static_cast<int>(w.read.size());
      for (int x = 0; x < nr; ++x) {
        const int* kernel_row = index.kernel_of.data() + static_cast<std::size_t>(w.read[x]) * nc;
        for (int y = x; y < nr; ++y) {
          const int k = kernel_row[w.read[y]];
          if (k < 0) continue;
          const double value = K.c[k] * u[K.p[k]] * u[K.q[k]];
          total[k] += d2 * value;
          annotated[k] += weighted * value;
        }
      }
      const double* wi = w.W.data() + static_cast<std::size_t>(i) * nd;
      for (int k : index.heritable_diagonal) {
        const double value = wi[K.p[k]];
        total[k] += d2 * value;
        annotated[k] += weighted * value;
      }
    }
    target.annot_het[g] = het;
  }

  const SweepData& d_;
  std::vector<SweepTarget>& targets_;
  bool trace_only_;
  PairTable pairs_;
  std::vector<TargetIndex> index_;
};

}  // namespace

void gene_sweep(const SweepData& data, std::vector<SweepTarget>& targets, bool trace_only,
                int n_threads) {
  const GeneSweep sweep(data, targets, trace_only);
  std::atomic<int> next{0};
  std::exception_ptr error;
  std::mutex error_lock;
  auto worker = [&]() {
    Scratch scratch;
    for (int g = next++; g < data.n_genes; g = next++) {
      try {
        sweep.run(g, scratch);
      } catch (...) {
        std::lock_guard<std::mutex> guard(error_lock);
        if (!error) error = std::current_exception();
        next = data.n_genes;
      }
    }
  };
  const int n_workers = std::max(1, std::min(n_threads, data.n_genes));
  if (n_workers == 1) {
    worker();
  } else {
    std::vector<std::thread> pool;
    for (int t = 0; t < n_workers; ++t) pool.emplace_back(worker);
    for (std::thread& thread : pool) thread.join();
  }
  if (error) std::rethrow_exception(error);
}

int match_gene_keys(const uint64_t* panel, const int64_t* panel_offset, const uint64_t* requested,
                    const int64_t* requested_offset, int n_genes, int32_t* located) {
  std::vector<std::pair<uint64_t, int32_t>> rows;
  std::vector<uint64_t> wanted;
  int repeated = -1;
  for (int g = 0; g < n_genes; ++g) {
    rows.clear();
    for (int64_t i = panel_offset[g]; i < panel_offset[g + 1]; ++i)
      rows.emplace_back(panel[i], static_cast<int32_t>(i - panel_offset[g]));
    std::sort(rows.begin(), rows.end());
    for (int64_t i = requested_offset[g]; i < requested_offset[g + 1]; ++i) {
      const auto it = std::upper_bound(rows.begin(), rows.end(),
                                       std::make_pair(requested[i], INT32_MAX));
      located[i] = (it != rows.begin() && std::prev(it)->first == requested[i])
                       ? std::prev(it)->second
                       : -1;
    }
    if (repeated < 0) {
      wanted.assign(requested + requested_offset[g], requested + requested_offset[g + 1]);
      std::sort(wanted.begin(), wanted.end());
      if (std::adjacent_find(wanted.begin(), wanted.end()) != wanted.end()) repeated = g;
    }
  }
  return repeated;
}

}  // namespace kasm
