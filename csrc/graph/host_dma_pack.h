// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace lmc::host_dma {
inline size_t header_bytes(size_t candidates) {
  // int32 row count, payload offset, then indices into the device slot map.
  return ((2 + candidates) * sizeof(int32_t) + 63) & ~size_t{63};
}
struct Row {
  int32_t lane, flat, token;
  int64_t slot = -1;
};
template <typename Slot>
void order_by_slot(std::vector<Row> &rows, const Slot *slots) {
  for (auto &row : rows) row.slot = slots[row.flat];
  std::sort(rows.begin(), rows.end(), [](const Row &a, const Row &b) {
    return a.slot < b.slot || (a.slot == b.slot && a.flat < b.flat);
  });
}
template <typename Index>
void select_rows(std::vector<Row> &out, const Index *selected,
                 const int32_t *counts, int lanes, int width) {
  out.clear();
  for (int lane = 0; lane < lanes; ++lane) {
    for (int col = 0; col < std::min(width, counts[lane]); ++col) {
      const int flat = lane * width + col;
      const auto token = selected[flat];
      if (token >= 0 && token <= INT32_MAX)
        out.push_back({lane, flat, static_cast<int32_t>(token)});
    }
  }
}
struct Packet { size_t bytes; int rows, threads; };
inline bool copy_row(const Row &row, const uintptr_t *lanes, int k_bytes, int pe_bytes,
                     uint8_t *dst_k, uint8_t *dst_pe) {
  // Source-owned table: logical limit, chunk size, K/PE address pairs.
  const auto *table = reinterpret_cast<const int64_t *>(lanes[row.lane]);
  if (!table || row.token >= table[0]) return false;
  const int chunk_size = static_cast<int>(table[1]);
  const int chunk = row.token / chunk_size, in_chunk = row.token % chunk_size;
  auto k = reinterpret_cast<const uint8_t *>(table[2 + 2 * chunk]);
  auto pe = reinterpret_cast<const uint8_t *>(table[3 + 2 * chunk]);
  if (!k || !pe) return false;
  std::memcpy(dst_k, k + size_t(in_chunk) * k_bytes, k_bytes);
  std::memcpy(dst_pe, pe + size_t(in_chunk) * pe_bytes, pe_bytes);
  return true;
}
inline int pack_range(int32_t *indices, uint8_t *dst, const std::vector<Row> &rows,
                      size_t begin, size_t end, const uintptr_t *lanes, int k_bytes, int pe_bytes) {
  int n = 0;
  for (size_t i = begin; i < end; ++i) {
    const auto &row = rows[i];
    if (!copy_row(row, lanes, k_bytes, pe_bytes, dst, dst + k_bytes)) continue;
    indices[n++] = row.flat;
    dst += k_bytes + pe_bytes;
  }
  return n;
}
inline int pack_planes_range(uint8_t *k, uint8_t *pe, uint8_t *valid, const std::vector<Row> &rows,
                             size_t begin, size_t end, const uintptr_t *tables, int k_bytes, int pe_bytes,
                             int64_t slot_count) {
  int n = 0;
  for (size_t i = begin; i < end; ++i) {
    const auto &row = rows[i];
    valid[i] = row.slot >= 0 && row.slot < slot_count &&
               copy_row(row, tables, k_bytes, pe_bytes, k + i * k_bytes, pe + i * pe_bytes);
    n += valid[i];
  }
  return n;
}
inline Packet finish_packet(uint8_t *out, size_t offset, int n, int row_bytes, int threads) {
  auto *header = reinterpret_cast<int32_t *>(out);
  if (!n) offset = header_bytes(0);
  header[0] = n;
  header[1] = static_cast<int32_t>(offset);
  return {offset + size_t(n) * row_bytes, n, threads};
}
inline Packet pack(uint8_t *out, const std::vector<Row> &rows,
                   const uintptr_t *lanes, int k_bytes, int pe_bytes) {
  const auto offset = header_bytes(rows.size());
  const int n = pack_range(reinterpret_cast<int32_t *>(out) + 2, out + offset,
                           rows, 0, rows.size(), lanes, k_bytes, pe_bytes);
  return finish_packet(out, offset, n, k_bytes + pe_bytes, 1);
}
} // namespace lmc::host_dma
