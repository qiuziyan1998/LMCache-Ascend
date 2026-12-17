// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "host_dma_pack.h"

namespace lmc::host_dma {
constexpr int ring_header_stride = 16;  // One resident miss-count cache line per request.
struct RingRange {
  size_t first;
  int64_t slot;
  int count;
};

inline bool select_ring_rows(std::vector<Row> &rows, std::vector<RingRange> &ranges,
                             const int32_t *ids, const int32_t *headers, int lanes, int width) {
  rows.clear();
  ranges.clear();
  for (int lane = 0; lane < lanes; ++lane) {
    const auto *h = headers + lane * ring_header_stride;
    const int count = h[0], cursor = h[1];
    const int capacity = h[5] ? h[5] : 2 * width;
    if (count == 0) continue;
    if (capacity < width || capacity > 32768 || count < 0 || count > width ||
        cursor < 0 || cursor >= capacity || h[2] <= 0 || h[3] <= 0)
      return false;
    const int64_t base = int64_t(h[2]) * h[3];
    const int tail = std::min(count, capacity - cursor);
    ranges.push_back({rows.size(), base + cursor, tail});
    if (tail < count) ranges.push_back({rows.size() + tail, base, count - tail});
    for (int col = 0; col < count; ++col) {
      const int flat = lane * width + col;
      if (ids[flat] < 0) return false;
      rows.push_back({lane, flat, ids[flat], base + (col < tail ? cursor + col : col - tail)});
    }
  }
  return true;
}

struct RingQueue {
  int rows = 0;
  std::vector<RingRange> ranges;
};

// Assign whole ring runs once per indexer. Only the descriptors are reordered:
// first still addresses the original packed K and PE planes for every layer.
inline void assign_ring_streams(std::vector<RingRange> &ranges, std::vector<RingQueue> &queues) {
  for (auto &queue : queues) {
    queue.ranges.clear();
    queue.rows = 0;
  }
  std::sort(ranges.begin(), ranges.end(), [](const RingRange &a, const RingRange &b) {
    return a.count == b.count ? a.first < b.first : a.count > b.count;
  });
  for (const auto &r : ranges) {
    auto lightest = std::min_element(queues.begin(), queues.end(),
                                    [](const auto &a, const auto &b) { return a.rows < b.rows; });
    lightest->ranges.push_back(r);
    lightest->rows += r.count;
  }
}

struct DirectBatch {
  std::vector<void *> src, dst;
  std::vector<size_t> sizes;
  size_t wire_rows = 0;
  void reserve(size_t descriptors) {
    src.reserve(descriptors);
    dst.reserve(descriptors);
    sizes.reserve(descriptors);
  }
  void prepare_ring(const std::vector<RingRange> &ranges, size_t rows, uint8_t *packed,
                    uintptr_t dst_k, uintptr_t dst_pe, int k_bytes, int pe_bytes) {
    src.clear();
    dst.clear();
    sizes.clear();
    wire_rows = 0;
    auto *pe = packed + rows * k_bytes;
    for (const auto &r : ranges) {
      wire_rows += r.count;
      src.push_back(packed + r.first * k_bytes);
      dst.push_back(reinterpret_cast<void *>(dst_k + size_t(r.slot) * k_bytes));
      sizes.push_back(size_t(r.count) * k_bytes);
      src.push_back(pe + r.first * pe_bytes);
      dst.push_back(reinterpret_cast<void *>(dst_pe + size_t(r.slot) * pe_bytes));
      sizes.push_back(size_t(r.count) * pe_bytes);
    }
  }
  bool prepare(const std::vector<Row> &rows, const uint8_t *valid, uint8_t *packed,
               uintptr_t dst_k, uintptr_t dst_pe, int k_bytes, int pe_bytes) {
    src.clear();
    dst.clear();
    sizes.clear();
    wire_rows = 0;
    auto *pe = packed + rows.size() * k_bytes;
    size_t previous = rows.size();
    for (size_t i = 0; i < rows.size();) {
      if (!valid[i]) {
        ++i;
        continue;
      }
      const int64_t slot = rows[i].slot;
      if (previous < rows.size() && rows[previous].slot == slot) {
        // A repeated destination must describe the same KV. Never issue
        // overlapping writes in one (unordered) ACL batch.
        if (std::memcmp(packed + previous * k_bytes, packed + i * k_bytes, k_bytes) ||
            std::memcmp(pe + previous * pe_bytes, pe + i * pe_bytes, pe_bytes))
          return false;
        ++i;
        continue;
      }
      size_t end = i + 1;
      while (end < rows.size() && valid[end] && rows[end].slot == rows[end - 1].slot + 1) ++end;
      wire_rows += end - i;
      src.push_back(packed + i * k_bytes);
      dst.push_back(reinterpret_cast<void *>(dst_k + size_t(slot) * k_bytes));
      sizes.push_back((end - i) * k_bytes);
      src.push_back(pe + i * pe_bytes);
      dst.push_back(reinterpret_cast<void *>(dst_pe + size_t(slot) * pe_bytes));
      sizes.push_back((end - i) * pe_bytes);
      previous = end - 1;
      i = end;
    }
    return true;
  }
};
} // namespace lmc::host_dma
