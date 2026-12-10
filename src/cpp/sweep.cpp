#include "sweep.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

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
  // Row a's pairs are (a, b) for b in [a, stop(a)), with id b + shift(a).
  int stop(int a) const { return a + row_len[a]; }
  int shift(int a) const { return row_pid[a] - a; }
};

// Per target: the design columns its low-rank kernels read.
struct TargetIndex {
  std::vector<char> column;

  TargetIndex(const SweepKernels& K, int n_cols) : column(n_cols, 0) {
    for (int k = 0; k < K.K; ++k)
      if (K.kind[k] == 0) column[K.p[k]] = column[K.q[k]] = 1;
  }
};

struct Scratch {
  std::vector<int> inv, row_ptr, col, nz_ptr, nz, key_of, key_e, key_f, key_t, slots, read, active,
      touched;
  std::vector<double> val, md, a, A, X, G, scores, colbeta, M, P1, P2, w2, S1, trace_d, quad_d,
      s, rdiag, U, W, G2, GA, DW, DAW;
  std::vector<char> diag_key;
};

class GeneSweep {
 public:
  GeneSweep(const SweepData& data, std::vector<SweepTarget>& targets, bool trace_only)
      : d_(data), targets_(targets), trace_only_(trace_only), pairs_(data.n_cols, data.owner) {
    for (const SweepTarget& target : targets_) {
      index_.emplace_back(target.kernels, data.n_cols);
      attributed_ |= target.annotation >= 0;
    }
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
        // Columns ascend, so j's first column >= ca only moves forward.
        int y0 = w.nz_ptr[j];
        const int y1 = w.nz_ptr[j + 1];
        for (int x = w.nz_ptr[i]; x < w.nz_ptr[i + 1]; ++x) {
          const int ca = w.nz[x];
          const double left = U(i, ca) * r;
          while (y0 < y1 && w.nz[y0] < ca) ++y0;
          const int stop = pairs_.stop(ca), shift = pairs_.shift(ca);
          for (int y = y0; y < y1 && w.nz[y] < stop; ++y) {
            const int cb = w.nz[y];
            w.X[static_cast<std::size_t>(cb + shift) * nk + k] += left * U(j, cb);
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
    if (attributed_) attribution_sums(n, off, w);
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
    // A gene without a block has every variant off the panel.
    const int b = std::max(d_.block[g], 0);
    const int64_t r0 = d_.row_offset[b];
    const int n_panel = d_.block[g] < 0 ? 0 : static_cast<int>(d_.row_offset[b + 1] - r0);
    w.inv.assign(n_panel, -1);
    for (int i = 0; i < n; ++i)
      if (d_.located[off + i] >= 0) w.inv[d_.located[off + i]] = i;
    w.row_ptr.assign(n + 1, 0);
    w.col.clear();
    w.val.clear();
    w.md.assign(n, 0.0);
    const int32_t* indptr = d_.indptr + d_.indptr_offset[b];
    const int64_t nnz0 = d_.nnz_offset[b];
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
    // With P = R U per partition, M[d][ab] = sum_i W_id P_ia P_ib. Variant i's
    // row in partition f is s_f - m_i a_f, where s_f = sum of r_ij U_j over its
    // stored neighbours j in f (zero for partitions without one). Expanding,
    //   M[d][ab] = S2[d][ab] - sum_f (S1[d][f][a] a_bf + a_af S1[d][f][b]) + w2[d] A[ab]
    // with S2 = sum W s_a s_b and S1 = sum W m s over stored neighbour sums,
    // so each variant only visits pairs of the columns its neighbours touch.
    const int nc = d_.n_cols, nd = d_.n_diag, np = pairs_.size();
    w.M.assign(static_cast<std::size_t>(nd) * np, 0.0);
    w.P1.assign(static_cast<std::size_t>(nd) * nd, 0.0);
    w.P2.assign(static_cast<std::size_t>(nd) * nd, 0.0);
    w.w2.assign(nd, 0.0);
    w.S1.assign(static_cast<std::size_t>(nd) * E * nc, 0.0);
    w.s.resize(nc);
    std::fill(w.s.begin(), w.s.end(), 0.0);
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
      w.active.clear();
      for (int dd = 0; dd < nd; ++dd) {
        w.w2[dd] += wi[dd] * (mi * mi);
        if (wi[dd] != 0.0) w.active.push_back(dd);
      }
      if (w.active.empty()) continue;
      // Neighbours grouped by partition: one sum s_f at a time.
      w.slots.clear();
      for (int t = w.row_ptr[i]; t < w.row_ptr[i + 1]; ++t) {
        const int f = part(w.col[t]);
        if (std::find(w.slots.begin(), w.slots.end(), f) == w.slots.end()) w.slots.push_back(f);
      }
      for (const int f : w.slots) {
        w.touched.clear();
        for (int t = w.row_ptr[i]; t < w.row_ptr[i + 1]; ++t) {
          const int j = w.col[t];
          if (part(j) != f) continue;
          for (int y = w.nz_ptr[j]; y < w.nz_ptr[j + 1]; ++y) {
            const int c = w.nz[y];
            if (w.s[c] == 0.0) w.touched.push_back(c);
            w.s[c] += w.val[t] * U(j, c);
          }
        }
        std::sort(w.touched.begin(), w.touched.end());
        w.touched.erase(std::unique(w.touched.begin(), w.touched.end()), w.touched.end());
        const int nt = static_cast<int>(w.touched.size());
        for (const int dd : w.active) {
          double* s1 = w.S1.data() + (static_cast<std::size_t>(dd) * E + f) * nc;
          const double scaled = wi[dd] * mi;
          for (int x = 0; x < nt; ++x) s1[w.touched[x]] += scaled * w.s[w.touched[x]];
        }
        for (int x = 0; x < nt; ++x) {
          const int a = w.touched[x];
          const double sa = w.s[a];
          const int stop = pairs_.stop(a), shift = pairs_.shift(a);
          for (int y = x; y < nt && w.touched[y] < stop; ++y) {
            const int pid = w.touched[y] + shift;
            const double product = sa * w.s[w.touched[y]];
            for (const int dd : w.active)
              w.M[static_cast<std::size_t>(dd) * np + pid] += wi[dd] * product;
          }
        }
        for (int x = 0; x < nt; ++x) w.s[w.touched[x]] = 0.0;
      }
    }
    const int* left = pairs_.left.data();
    const int* right = pairs_.right.data();
    for (int dd = 0; dd < nd; ++dd) {
      double* m = w.M.data() + static_cast<std::size_t>(dd) * np;
      const double* s1 = w.S1.data() + static_cast<std::size_t>(dd) * E * nc;
      for (int pid = 0; pid < np; ++pid) {
        const int a = left[pid], b = right[pid];
        const double* aa = w.a.data() + static_cast<std::size_t>(a) * E;
        const double* ab = w.a.data() + static_cast<std::size_t>(b) * E;
        double cross = 0.0;
        for (int f = 0; f < E; ++f)
          cross += s1[static_cast<std::size_t>(f) * nc + a] * ab[f] +
                   aa[f] * s1[static_cast<std::size_t>(f) * nc + b];
        m[pid] += w.w2[dd] * w.A[pid] - cross;
      }
    }
  }

  // Burden-pair value c1 c2 / 2 (frob(p1, p2, q1, q2) + frob(p1, q2, q1, p2)),
  // where frob(a, b, c, d) sums C_ab[e, f] C_cd[e, f] over all partition
  // pairs. Linked pairs are stored in X; an unlinked pair holds a_a[e] a_b[f],
  // so the unlinked part of both terms is the same A_ac A_bd minus its linked
  // share: it is computed once, and one pass over the linked keys forms both
  // stored sums. Each sum keeps its own order, so the values are those of two
  // separate passes.
  double burden_pair(int p1, int q1, int p2, int q2, int E, int nk, const Scratch& w) const {
    const double* xa = w.X.data() + static_cast<std::size_t>(pairs_(p1, p2)) * nk;
    const double* xb = w.X.data() + static_cast<std::size_t>(pairs_(q1, q2)) * nk;
    const double* xc = w.X.data() + static_cast<std::size_t>(pairs_(p1, q2)) * nk;
    const double* xd = w.X.data() + static_cast<std::size_t>(pairs_(q1, p2)) * nk;
    // A block stored for (b, a) with a > b is read transposed; when both
    // blocks of a term are, neither needs to be.
    const int first = transposed(p1 > p2, q1 > q2);
    const int second = transposed(p1 > q2, q1 > p2);
    double s1 = 0.0, s2 = 0.0;
    switch (first * 3 + second) {
      case 0: dots<0, 0>(xa, xb, xc, xd, nk, w, s1, s2); break;
      case 1: dots<0, 1>(xa, xb, xc, xd, nk, w, s1, s2); break;
      case 2: dots<0, 2>(xa, xb, xc, xd, nk, w, s1, s2); break;
      case 3: dots<1, 0>(xa, xb, xc, xd, nk, w, s1, s2); break;
      case 4: dots<1, 1>(xa, xb, xc, xd, nk, w, s1, s2); break;
      case 5: dots<1, 2>(xa, xb, xc, xd, nk, w, s1, s2); break;
      case 6: dots<2, 0>(xa, xb, xc, xd, nk, w, s1, s2); break;
      case 7: dots<2, 1>(xa, xb, xc, xd, nk, w, s1, s2); break;
      default: dots<2, 2>(xa, xb, xc, xd, nk, w, s1, s2); break;
    }
    if (nk < E * E) {
      const double* ap = w.a.data() + static_cast<std::size_t>(p1) * E;
      const double* aq = w.a.data() + static_cast<std::size_t>(q1) * E;
      const double* ar = w.a.data() + static_cast<std::size_t>(p2) * E;
      const double* as = w.a.data() + static_cast<std::size_t>(q2) * E;
      const int* ke = w.key_e.data();
      const int* kf = w.key_f.data();
      double linked = 0.0;
      for (int k = 0; k < nk; ++k) linked += (ap[ke[k]] * aq[ke[k]]) * (ar[kf[k]] * as[kf[k]]);
      const double unlinked = w.A[pairs_(p1, q1)] * w.A[pairs_(p2, q2)] - linked;
      s1 += unlinked;
      s2 += unlinked;
    }
    return s1 + s2;
  }

  // 0: read both blocks as stored; 1: the first transposed; 2: the second.
  static int transposed(bool t1, bool t2) { return t1 == t2 ? 0 : t1 ? 1 : 2; }

  template <int M1, int M2>
  static void dots(const double* xa, const double* xb, const double* xc, const double* xd,
                   int nk, const Scratch& w, double& s1, double& s2) {
    const int* kt = w.key_t.data();
    for (int k = 0; k < nk; ++k) {
      s1 += xa[M1 == 1 ? kt[k] : k] * xb[M1 == 2 ? kt[k] : k];
      s2 += xc[M2 == 1 ? kt[k] : k] * xd[M2 == 2 ? kt[k] : k];
    }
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
      return K.c[k1] * K.c[k2] / 2 * burden_pair(p1, q1, p2, q2, E, nk, w);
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
  // diagonal c U_p U_q is c times the d^2-weighted product of its two design
  // columns, so the unannotated weights come from the gene's shared column
  // products G2 and diagonal sums DW, and the annotated ones from the same
  // sums over annotated variants, restricted to the columns the target reads.
  void attribution_sums(int n, int64_t off, Scratch& w) const {
    const int nc = d_.n_cols, nd = d_.n_diag;
    w.G2.assign(pairs_.size(), 0.0);
    w.DW.assign(nd, 0.0);
    for (int i = 0; i < n; ++i) {
      const double d2 = d_.scale[off + i] * d_.scale[off + i];
      const double* u = w.U.data() + static_cast<std::size_t>(i) * nc;
      for (int x = w.nz_ptr[i]; x < w.nz_ptr[i + 1]; ++x) {
        const int a = w.nz[x];
        const double left = d2 * u[a];
        const int stop = pairs_.stop(a), shift = pairs_.shift(a);
        for (int y = x; y < w.nz_ptr[i + 1] && w.nz[y] < stop; ++y)
          w.G2[w.nz[y] + shift] += left * u[w.nz[y]];
      }
      const double* wi = w.W.data() + static_cast<std::size_t>(i) * nd;
      for (int dd = 0; dd < nd; ++dd) w.DW[dd] += d2 * wi[dd];
    }
  }

  void attribution(SweepTarget& target, const TargetIndex& index, int g, int n, int64_t off,
                   Scratch& w) const {
    const SweepKernels& K = target.kernels;
    const int nc = d_.n_cols, nd = d_.n_diag;
    const double* annotation =
        d_.annotation + static_cast<std::size_t>(target.annotation) * d_.n_rows + off;
    w.GA.assign(pairs_.size(), 0.0);
    w.DAW.assign(nd, 0.0);
    double het = 0.0;
    for (int i = 0; i < n; ++i) {
      const double d2 = d_.scale[off + i] * d_.scale[off + i];
      const double ann = annotation[i];
      het += ann * d2;
      if (ann == 0.0) continue;
      const double weighted = d2 * ann;
      const double* u = w.U.data() + static_cast<std::size_t>(i) * nc;
      w.read.clear();
      for (int t = w.nz_ptr[i]; t < w.nz_ptr[i + 1]; ++t)
        if (index.column[w.nz[t]]) w.read.push_back(w.nz[t]);
      const int nr = static_cast<int>(w.read.size());
      for (int x = 0; x < nr; ++x) {
        const int a = w.read[x];
        const double left = weighted * u[a];
        const int stop = pairs_.stop(a), shift = pairs_.shift(a);
        for (int y = x; y < nr && w.read[y] < stop; ++y) w.GA[w.read[y] + shift] += left * u[w.read[y]];
      }
      const double* wi = w.W.data() + static_cast<std::size_t>(i) * nd;
      for (int dd = 0; dd < nd; ++dd) w.DAW[dd] += weighted * wi[dd];
    }
    double* total = target.total_weights + static_cast<std::size_t>(g) * K.K;
    double* annotated = target.annot_weights + static_cast<std::size_t>(g) * K.K;
    for (int k = 0; k < K.K; ++k) {
      if (K.kind[k] == 0) {
        const int pid = pairs_(K.p[k], K.q[k]);
        total[k] = K.c[k] * w.G2[pid];
        annotated[k] = K.c[k] * w.GA[pid];
      } else if (K.kind[k] == 1) {
        total[k] = w.DW[K.p[k]];
        annotated[k] = w.DAW[K.p[k]];
      } else {
        total[k] = annotated[k] = 0.0;
      }
    }
    target.annot_het[g] = het;
  }

  const SweepData& d_;
  std::vector<SweepTarget>& targets_;
  bool trace_only_;
  PairTable pairs_;
  std::vector<TargetIndex> index_;
  bool attributed_ = false;
};

}  // namespace

void gene_sweep(const SweepData& data, std::vector<SweepTarget>& targets, bool trace_only) {
  const GeneSweep sweep(data, targets, trace_only);
  Scratch scratch;
  for (int g = 0; g < data.n_genes; ++g) sweep.run(g, scratch);
}

}  // namespace kasm
