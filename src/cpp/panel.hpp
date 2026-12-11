// Variant IDs and the stored LD panel: canonical ID checks, genomic order,
// matching requested IDs to panel rows, and unpacking the panel's per-gene
// blocks. A list of strings is an array of views, one per item.
#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

namespace kasm {

// Flags each ID that is not canonical [chrom]:[pos]:[ref]:[alt] (chrom 1-22,
// X, Y or MT; pos a positive 64-bit integer without leading zeros; nonempty
// alleles) and returns how many were flagged.
std::int64_t check_variant_ids(const std::string_view* ids, std::int64_t n, std::uint8_t* bad);

// Writes the rows of canonical IDs in genomic order: by chromosome rank (1-22,
// then X, Y, MT), position, reference and alternate allele bytes, then gene
// code when gene is given (-1 first), then row. With gene, rows then group by
// gene, rows of code -1 first and genes in the order of their first row,
// keeping that order within each gene.
void variant_order(const std::string_view* ids, std::int64_t n, const std::int32_t* gene,
                   std::int64_t* order);

// Gene g's panel IDs are the lines of panel[begin[g], end[g]) after trailing
// newlines are dropped. Writes each gene's panel ID count and, for each
// requested ID (gene g owns rows [gene_offset[g], gene_offset[g + 1])), the
// last panel row of its gene with the same ID, or -1.
void match_panel_ids(const char* panel, const std::int64_t* begin, const std::int64_t* end,
                     const std::string_view* requested, const std::int64_t* gene_offset,
                     int n_genes, std::int64_t* n_ids, std::int32_t* located);

enum PanelError : std::int32_t {
  kPanelOk = 0,
  kPanelBadOffsets,  // CSR row offsets
  kPanelBadIndex,    // CSR column index
  kPanelNonFinite,
  kPanelNotSymmetric,  // unsorted, repeated or unmirrored column indices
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
                         double* data, double* mean, std::int32_t* error);

}  // namespace kasm
