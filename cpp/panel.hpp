// Variant IDs and the stored LD panel: canonical ID checks, matching requested
// IDs to panel rows, and unpacking the panel's per-gene blocks.
//
// A list of strings is one byte buffer with n + 1 offsets: item i is bytes
// [offset[i], offset[i + 1]).
#pragma once

#include <cstdint>
#include <vector>

namespace kasm {

// Flags each ID that is not canonical [chrom]:[pos]:[ref]:[alt] (chrom 1-22,
// X, Y or MT; pos a positive 64-bit integer without leading zeros; nonempty
// alleles) and returns how many were flagged.
std::int64_t check_variant_ids(const char* data, const std::int64_t* offset, std::int64_t n,
                               std::uint8_t* bad);

// The first row whose ID equals an earlier row's, or -1.
std::int64_t find_repeated_id(const char* data, const std::int64_t* offset, std::int64_t n);

// Gene g's panel IDs are the lines of panel[begin[g], end[g]) after trailing
// newlines are dropped. Writes each gene's panel ID count and, for each
// requested ID (gene g owns rows [gene_offset[g], gene_offset[g + 1])), the
// last panel row of its gene with the same ID, or -1. Returns the first gene
// that requests one ID twice, or -1.
int match_panel_ids(const char* panel, const std::int64_t* begin, const std::int64_t* end,
                    const char* requested, const std::int64_t* offset,
                    const std::int64_t* gene_offset, int n_genes, std::int64_t* n_ids,
                    std::int32_t* located, int n_threads);

enum PanelError : std::int32_t {
  kPanelOk = 0,
  kPanelBadOffsets,  // CSR row offsets
  kPanelBadIndex,    // CSR column index
  kPanelNonFinite,
};

// Copies each stored block (a 24-byte header the caller has checked, then
// rows + 1 CSR offsets, nnz column indices, nnz values and the rows-long
// mean) into the concatenated buffers: offsets at indptr + indptr_at[k],
// entries at indices/data + nnz_at[k] and the mean at mean + row_at[k].
// Validates the CSR structure and that every value is finite.
void unpack_panel_blocks(const std::vector<const std::uint8_t*>& payloads,
                         const std::int64_t* rows, const std::int64_t* nnz,
                         const std::int64_t* row_at, const std::int64_t* indptr_at,
                         const std::int64_t* nnz_at, std::int32_t* indptr, std::int32_t* indices,
                         double* data, double* mean, std::int32_t* error, int n_threads);

}  // namespace kasm
