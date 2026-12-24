#include "panel.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string_view>
#include <vector>

namespace kasm {
namespace {

std::uint64_t mix(std::uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return x;
}

// A 64-bit hash for bucketing; equal hashes are always confirmed bytewise.
std::uint64_t hash_bytes(std::string_view s) {
  std::uint64_t h = 0x9E3779B97F4A7C15ULL ^ s.size();
  const char* p = s.data();
  std::size_t n = s.size();
  for (; n >= 8; p += 8, n -= 8) {
    std::uint64_t word;
    std::memcpy(&word, p, 8);
    h = (h ^ mix(word)) * 0x9E3779B97F4A7C15ULL;
  }
  std::uint64_t tail = 0;
  std::memcpy(&tail, p, n);
  return mix(h ^ mix(tail ^ (static_cast<std::uint64_t>(n) << 56)));
}

bool canonical_chrom(std::string_view c) {
  if (c == "X" || c == "Y" || c == "MT") return true;
  if (c.empty() || c.size() > 2 || c[0] < '1' || c[0] > '9') return false;
  if (c.size() == 1) return true;
  if (c[1] < '0' || c[1] > '9') return false;
  return (c[0] - '0') * 10 + (c[1] - '0') <= 22;
}

// Digits without a leading zero that fit a signed 64-bit integer.
bool canonical_position(std::string_view p) {
  static constexpr std::string_view kMax = "9223372036854775807";
  if (p.empty() || p[0] == '0' || p.size() > kMax.size()) return false;
  for (char c : p)
    if (c < '0' || c > '9') return false;
  return p.size() < kMax.size() || p <= kMax;
}

bool canonical_id(std::string_view id) {
  std::size_t colon[3], found = 0;
  for (std::size_t i = 0; i < id.size(); ++i)
    if (id[i] == ':') {
      if (found == 3) return false;
      colon[found++] = i;
    }
  if (found != 3) return false;
  return canonical_chrom(id.substr(0, colon[0])) &&
         canonical_position(id.substr(colon[0] + 1, colon[1] - colon[0] - 1)) &&
         colon[2] > colon[1] + 1 && colon[2] + 1 < id.size();
}

// An ID's chromosome rank, position and alleles, read as canonical; an ID
// that is not still yields fields from its own bytes.
struct VariantKey {
  int chrom;
  std::uint64_t pos;
  std::string_view ref, alt;
};

VariantKey variant_key(std::string_view id) {
  std::string_view part[4];
  std::size_t start = 0;
  for (int k = 0; k < 3; ++k) {
    const std::size_t colon = std::min(id.find(':', start), id.size());
    part[k] = id.substr(start, colon - start);
    start = std::min(colon + 1, id.size());
  }
  part[3] = id.substr(start);
  int chrom = 0;
  if (part[0] == "X") chrom = 23;
  else if (part[0] == "Y") chrom = 24;
  else if (part[0] == "MT") chrom = 25;
  else if (part[0].size() <= 2)
    for (char c : part[0]) chrom = chrom * 10 + (c - '0');
  if (chrom < 0 || chrom > 25) chrom = 0;
  std::uint64_t pos = 0;
  for (char c : part[1]) pos = pos * 10 + static_cast<std::uint64_t>(c - '0');
  return {chrom, pos, part[2], part[3]};
}

int bit_width(std::uint64_t x) {
  int bits = 0;
  for (; x != 0; x >>= 1) ++bits;
  return bits;
}

}  // namespace

std::int64_t check_variant_ids(const std::string_view* ids, std::int64_t n, std::uint8_t* bad) {
  std::int64_t count = 0;
  for (std::int64_t i = 0; i < n; ++i) {
    bad[i] = !canonical_id(ids[i]);
    count += bad[i];
  }
  return count;
}

void variant_order(const std::string_view* ids, std::int64_t n, const std::int32_t* gene,
                   std::int64_t* order) {
  const std::size_t rows = static_cast<std::size_t>(n);
  // Rows by chromosome and position, ties in row order. For any genome the
  // chromosome, position and row pack into one 64-bit key; keys are distinct,
  // as each holds its row, so sorting them orders the rows. Otherwise rows
  // are compared.
  const int row_bits = bit_width(rows > 1 ? rows - 1 : 0);
  const int pos_bits = 59 - row_bits;
  std::vector<std::uint64_t> key(rows);
  bool packed = pos_bits > 0;
  for (std::size_t i = 0; packed && i < rows; ++i) {
    const VariantKey v = variant_key(ids[i]);
    packed = (v.pos >> pos_bits) == 0;
    key[i] = (((static_cast<std::uint64_t>(v.chrom) << pos_bits) | v.pos) << row_bits) | i;
  }
  std::vector<std::uint8_t> chrom;
  std::vector<std::uint64_t> pos;
  if (packed) {
    std::sort(key.begin(), key.end());
    const std::uint64_t row_mask = (std::uint64_t{1} << row_bits) - 1;
    for (std::size_t k = 0; k < rows; ++k) {
      order[k] = static_cast<std::int64_t>(key[k] & row_mask);
      key[k] >>= row_bits;
    }
  } else {
    chrom.resize(rows);
    pos.resize(rows);
    for (std::size_t i = 0; i < rows; ++i) {
      const VariantKey v = variant_key(ids[i]);
      chrom[i] = static_cast<std::uint8_t>(v.chrom);
      pos[i] = v.pos;
      order[i] = static_cast<std::int64_t>(i);
    }
    std::stable_sort(order, order + rows, [&](std::int64_t a, std::int64_t b) {
      return chrom[a] != chrom[b] ? chrom[a] < chrom[b] : pos[a] < pos[b];
    });
  }
  const auto same = [&](std::size_t k) {
    if (packed) return key[k] == key[k - 1];
    const std::int64_t a = order[k], b = order[k - 1];
    return chrom[a] == chrom[b] && pos[a] == pos[b];
  };
  // Rows at one chromosome and position go by alleles, then gene, then row.
  struct Tie {
    std::string_view ref, alt;
    std::int32_t gene;
    std::int64_t row;
  };
  std::vector<Tie> ties;
  for (std::size_t first = 0; first < rows;) {
    std::size_t last = first + 1;
    while (last < rows && same(last)) ++last;
    if (last - first > 1) {
      ties.clear();
      for (std::size_t k = first; k < last; ++k) {
        const VariantKey v = variant_key(ids[order[k]]);
        ties.push_back({v.ref, v.alt, gene ? gene[order[k]] : 0, order[k]});
      }
      std::sort(ties.begin(), ties.end(), [](const Tie& a, const Tie& b) {
        if (a.ref != b.ref) return a.ref < b.ref;
        if (a.alt != b.alt) return a.alt < b.alt;
        if (a.gene != b.gene) return a.gene < b.gene;
        return a.row < b.row;
      });
      for (std::size_t k = first; k < last; ++k) order[k] = ties[k - first].row;
    }
    first = last;
  }
  if (gene) {
    // Rank genes by their first row in this order; code -1 sorts first.
    std::int32_t top = -1;
    for (std::size_t i = 0; i < rows; ++i) top = std::max(top, gene[i]);
    std::vector<std::int64_t> rank(static_cast<std::size_t>(top) + 1, -1);
    std::int64_t ranked = 0;
    for (std::size_t k = 0; k < rows; ++k) {
      const std::int32_t g = gene[order[k]];
      if (g >= 0 && rank[g] < 0) rank[g] = ranked++;
    }
    std::vector<std::int64_t> start(static_cast<std::size_t>(ranked) + 2, 0);
    for (std::size_t k = 0; k < rows; ++k) {
      const std::int32_t g = gene[order[k]];
      ++start[(g < 0 ? 0 : rank[g] + 1) + 1];
    }
    for (std::size_t b = 0; b + 1 < start.size(); ++b) start[b + 1] += start[b];
    std::vector<std::int64_t> grouped(rows);
    for (std::size_t k = 0; k < rows; ++k) {
      const std::int32_t g = gene[order[k]];
      grouped[start[g < 0 ? 0 : rank[g] + 1]++] = order[k];
    }
    std::copy(grouped.begin(), grouped.end(), order);
  }
}

void match_panel_ids(const char* panel, const std::int64_t* begin, const std::int64_t* end,
                     const std::string_view* requested, const std::int64_t* gene_offset,
                     int n_genes, std::int64_t* n_ids, std::int32_t* located) {
  // Reused across genes: the gene's panel lines and an open-addressing table
  // of line rows; slots hold row + 1, 0 when empty.
  struct Scratch {
    std::vector<std::string_view> lines;
    std::vector<std::uint64_t> hashes;
    std::vector<std::int32_t> slots;
  } w;
  for (int g = 0; g < n_genes; ++g) {
    std::int64_t b = begin[g], e = end[g];
    while (e > b && (panel[e - 1] == '\n' || panel[e - 1] == '\r')) --e;
    w.lines.clear();
    while (b < e) {
      const void* newline = std::memchr(panel + b, '\n', static_cast<std::size_t>(e - b));
      const std::int64_t at = newline ? static_cast<const char*>(newline) - panel : e;
      // A CRLF line ends like an LF one, as in Python's splitlines.
      const std::int64_t stop = at > b && panel[at - 1] == '\r' ? at - 1 : at;
      w.lines.emplace_back(panel + b, static_cast<std::size_t>(stop - b));
      b = at + 1;
    }
    const std::size_t n = w.lines.size();
    const std::int64_t r0 = gene_offset[g], r1 = gene_offset[g + 1];
    n_ids[g] = static_cast<std::int64_t>(n);
    std::size_t capacity = 16;
    while (capacity < 2 * std::max<std::size_t>(n, static_cast<std::size_t>(r1 - r0))) capacity *= 2;
    const std::size_t mask = capacity - 1;
    // Later rows replace earlier equal rows, so lookups find the last one.
    w.hashes.resize(n);
    w.slots.assign(capacity, 0);
    for (std::size_t r = 0; r < n; ++r) {
      const std::uint64_t h = w.hashes[r] = hash_bytes(w.lines[r]);
      std::size_t at = h & mask;
      while (w.slots[at] != 0 && !(w.hashes[w.slots[at] - 1] == h && w.lines[w.slots[at] - 1] == w.lines[r]))
        at = (at + 1) & mask;
      w.slots[at] = static_cast<std::int32_t>(r + 1);
    }
    for (std::int64_t i = r0; i < r1; ++i) {
      const std::string_view id = requested[i];
      const std::uint64_t h = hash_bytes(id);
      std::size_t at = h & mask;
      located[i] = -1;
      for (; w.slots[at] != 0; at = (at + 1) & mask) {
        const std::int32_t row = w.slots[at] - 1;
        if (w.hashes[row] == h && w.lines[row] == id) {
          located[i] = row;
          break;
        }
      }
    }
  }
}

void unpack_panel_blocks(const std::vector<const std::uint8_t*>& payloads,
                         const std::int64_t* rows, const std::int64_t* nnz,
                         const std::int64_t* row_at, const std::int64_t* indptr_at,
                         const std::int64_t* nnz_at, std::int32_t* indptr, std::int32_t* indices,
                         double* data, double* mean, std::int32_t* error) {
  constexpr std::size_t kHeader = 24;
  for (std::size_t k = 0; k < payloads.size(); ++k) {
    const std::int64_t n = rows[k], z = nnz[k];
    const std::uint8_t* at = payloads[k] + kHeader;
    std::int32_t* ip = indptr + indptr_at[k];
    std::int32_t* ix = indices + nnz_at[k];
    double* values = data + nnz_at[k];
    double* m = mean + row_at[k];
    // The format is little-endian, as are the supported platforms.
    std::memcpy(ip, at, sizeof(std::int32_t) * (n + 1));
    at += sizeof(std::int32_t) * (n + 1);
    std::memcpy(ix, at, sizeof(std::int32_t) * z);
    at += sizeof(std::int32_t) * z;
    std::memcpy(values, at, sizeof(double) * z);
    at += sizeof(double) * z;
    std::memcpy(m, at, sizeof(double) * n);
    error[k] = kPanelOk;
    bool offsets_ok = ip[0] == 0 && ip[n] == z;
    for (std::int64_t r = 0; r < n && offsets_ok; ++r) offsets_ok = ip[r + 1] >= ip[r];
    if (!offsets_ok) {
      error[k] = kPanelBadOffsets;
      continue;
    }
    bool indices_ok = true;
    for (std::int64_t t = 0; t < z && indices_ok; ++t) indices_ok = ix[t] >= 0 && ix[t] < n;
    if (!indices_ok) {
      error[k] = kPanelBadIndex;
      continue;
    }
    // The sweep reads each block as a structurally symmetric matrix with
    // sorted, distinct column indices, as the writer stores it. Rows are
    // visited in order, so the mirror of entry (r, c), c > r, is the next
    // unmatched entry of row c.
    bool canonical = true;
    for (std::int64_t r = 0; r < n && canonical; ++r)
      for (std::int32_t t = ip[r] + 1; t < ip[r + 1] && canonical; ++t) canonical = ix[t - 1] < ix[t];
    std::vector<std::int32_t> mirror(ip, ip + n);
    for (std::int64_t r = 0; r < n && canonical; ++r)
      for (std::int32_t t = ip[r]; t < ip[r + 1] && canonical; ++t) {
        const std::int32_t c = ix[t];
        if (c < r) continue;
        if (c == r) {
          canonical = mirror[r] == t;
          ++mirror[r];
          continue;
        }
        const std::int32_t u = mirror[c]++;
        canonical = u < ip[c + 1] && ix[u] == r;
      }
    for (std::int64_t r = 0; r < n && canonical; ++r)
      canonical = mirror[r] == ip[r + 1] || ix[mirror[r]] > r;
    if (!canonical) {
      error[k] = kPanelNotSymmetric;
      continue;
    }
    bool finite = true;
    for (std::int64_t t = 0; t < z; ++t) finite &= std::isfinite(values[t]);
    for (std::int64_t r = 0; r < n; ++r) finite &= std::isfinite(m[r]);
    if (!finite) error[k] = kPanelNonFinite;
  }
}

}  // namespace kasm
