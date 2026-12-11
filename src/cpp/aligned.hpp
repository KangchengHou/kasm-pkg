// A gene's scaled LD matrix, aligned to its variants, read from the
// concatenated panel blocks.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace kasm {

// The panel blocks of kasm.ldm.PanelBlocks with the per-variant scale. Block
// b owns rows [row_offset[b], row_offset[b + 1]) of mean, CSR offsets from
// indptr_offset[b] and entries from nnz_offset[b]; gene g reads block
// block[g], none when it is -1, and located gives each variant's row in it,
// -1 off the panel.
struct PanelArrays {
  const int32_t* located = nullptr;
  const double* scale = nullptr;
  const int32_t* block = nullptr;
  const int64_t* row_offset = nullptr;
  const int64_t* indptr_offset = nullptr;
  const int64_t* nnz_offset = nullptr;
  const int32_t* indptr = nullptr;
  const int32_t* indices = nullptr;
  const double* data = nullptr;
  const double* mean = nullptr;
};

// Gene g's LD over variants [off, off + n) is R = D S D - m m': the sparse
// rows (row_ptr, col, val) of D S D, with an identity row for a variant off
// the panel, and the scaled mean m = D v in md. inv is scratch.
inline void align_gene(const PanelArrays& p, int g, int n, int64_t off, std::vector<int>& inv,
                       std::vector<int>& row_ptr, std::vector<int>& col, std::vector<double>& val,
                       std::vector<double>& md) {
  // A gene without a block has every variant off the panel.
  const int b = std::max(p.block[g], 0);
  const int64_t r0 = p.row_offset[b];
  const int n_panel = p.block[g] < 0 ? 0 : static_cast<int>(p.row_offset[b + 1] - r0);
  inv.assign(n_panel, -1);
  for (int i = 0; i < n; ++i)
    if (p.located[off + i] >= 0) inv[p.located[off + i]] = i;
  row_ptr.assign(n + 1, 0);
  col.clear();
  val.clear();
  md.assign(n, 0.0);
  const int32_t* indptr = p.indptr + p.indptr_offset[b];
  const int64_t nnz0 = p.nnz_offset[b];
  for (int i = 0; i < n; ++i) {
    const double di = p.scale[off + i];
    const int r = p.located[off + i];
    if (r < 0) {
      col.push_back(i);
      val.push_back(1.0 * (di * di));
    } else {
      for (int t = indptr[r]; t < indptr[r + 1]; ++t) {
        const int j = inv[p.indices[nnz0 + t]];
        if (j < 0) continue;
        col.push_back(j);
        val.push_back(p.data[nnz0 + t] * (di * p.scale[off + j]));
      }
      md[i] = di * p.mean[r0 + r];
    }
    row_ptr[i + 1] = static_cast<int>(col.size());
  }
}

}  // namespace kasm
