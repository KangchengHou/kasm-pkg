#include "panel.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string_view>
#include <utility>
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

std::string_view item(const char* data, const std::int64_t* offset, std::int64_t i) {
  return {data + offset[i], static_cast<std::size_t>(offset[i + 1] - offset[i])};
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

}  // namespace

std::int64_t check_variant_ids(const char* data, const std::int64_t* offset, std::int64_t n,
                               std::uint8_t* bad) {
  std::int64_t count = 0;
  for (std::int64_t i = 0; i < n; ++i) {
    bad[i] = !canonical_id(item(data, offset, i));
    count += bad[i];
  }
  return count;
}

std::int64_t find_repeated_id(const char* data, const std::int64_t* offset, std::int64_t n) {
  // Bucket rows by their hash's top bits, then sort each small bucket.
  constexpr int kBits = 16;
  std::vector<std::uint64_t> hashes(n);
  std::vector<std::int64_t> start((1 << kBits) + 1, 0);
  for (std::int64_t i = 0; i < n; ++i) {
    hashes[i] = hash_bytes(item(data, offset, i));
    ++start[(hashes[i] >> (64 - kBits)) + 1];
  }
  for (int b = 0; b < (1 << kBits); ++b) start[b + 1] += start[b];
  std::vector<std::int64_t> fill(start.begin(), start.end() - 1);
  std::vector<std::pair<std::uint64_t, std::int64_t>> sorted(n);
  for (std::int64_t i = 0; i < n; ++i) sorted[fill[hashes[i] >> (64 - kBits)]++] = {hashes[i], i};
  hashes = {};
  std::int64_t repeated = -1;
  for (int b = 0; b < (1 << kBits); ++b) {
    auto first = sorted.begin() + start[b], last = sorted.begin() + start[b + 1];
    std::sort(first, last);
    for (auto j = first; j != last; ++j)
      for (auto k = j; k != first && (k - 1)->first == j->first; --k)
        if (item(data, offset, (k - 1)->second) == item(data, offset, j->second) &&
            (repeated < 0 || j->second < repeated))
          repeated = j->second;
  }
  return repeated;
}

void match_panel_ids(const char* panel, const std::int64_t* begin, const std::int64_t* end,
                     const char* requested, const std::int64_t* offset,
                     const std::int64_t* gene_offset, int n_genes, std::int64_t* n_ids,
                     std::int32_t* located) {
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
      const std::string_view id = item(requested, offset, i);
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
