// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "host_dma_direct.h"

namespace lmc::host_dma {
// Matches SparseGraphCopy::Run<true> exactly, including one-row and empty shards.
struct TpSlice {
  size_t first, rows;
  TpSlice(size_t total, size_t world, size_t rank)
      : first(rank * (total / world) + std::min(rank, total % world)),
        rows(total / world + (rank < total % world)) {}
};

struct TpRun {
  size_t k_offset, pe_offset;
  int64_t slot;
  int count;
};

// Pack local rows only. The all-gather packets are [K_i, PE_i, <= one row of
// padding]. Split a local D2D range only where the owning rank changes.
// This plan is reusable for all layers sharing one set of misses.
inline bool plan_tp_ring(std::vector<Row> &rows, std::vector<TpRun> &runs,
                         const int32_t *ids, const int32_t *headers, int lanes, int width,
                         int k, int pe, int rank, int world, size_t total, int64_t slot_capacity) {
  rows.clear();
  runs.clear();
  if (world < 2 || rank < 0 || rank >= world) return false;
  const size_t stride = ((total + world - 1) / world) * (k + pe);
  int owner = 0;
  TpSlice shard(total, world, owner);
  size_t first = 0;
  for (int lane = 0; lane < lanes; ++lane) {
    const auto *h = headers + lane * ring_header_stride;
    const int count = h[0], cursor = h[1], capacity = h[5] ? h[5] : 2 * width;
    if (!count) continue;
    if (count < 0 || count > width || first + count > total ||
        capacity < width || capacity > 32768 || cursor < 0 || cursor >= capacity ||
        h[2] <= 0 || h[3] <= 0) return false;
    const int64_t base = int64_t(h[2]) * h[3];
    int slot = cursor;
    for (int col = 0; col < count;) {
      if (first == shard.first + shard.rows) {
        if (++owner >= world) return false;
        shard = TpSlice(total, world, owner);
      }
      const auto offset = first - shard.first;
      const int n = std::min({count - col, capacity - slot, static_cast<int>(shard.rows - offset)});
      if (n < 1 || base + slot > slot_capacity - n) return false;
      runs.push_back({stride * owner + offset * k, stride * owner + shard.rows * k + offset * pe,
                      base + slot, n});
      if (rank == owner) {
        for (int i = 0; i < n; ++i) {
          const int flat = lane * width + col + i;
          if (ids[flat] < 0) return false;
          rows.push_back({lane, flat, ids[flat], base + slot + i});
        }
      }
      first += n;
      col += n;
      slot += n;
      if (slot == capacity) slot = 0;
    }
  }
  return first == total && rows.size() == TpSlice(total, world, rank).rows;
}

inline void tp_destinations(DirectBatch &out, const std::vector<TpRun> &runs, uint8_t *gathered,
                            uintptr_t k_dst, uintptr_t pe_dst, int k, int pe) {
  out.src.clear();
  out.dst.clear();
  out.sizes.clear();
  out.wire_rows = 0;
  for (const auto &r : runs) {
    out.src.push_back(gathered + r.k_offset);
    out.dst.push_back(reinterpret_cast<void *>(k_dst + r.slot * k));
    out.sizes.push_back(size_t(r.count) * k);
    out.src.push_back(gathered + r.pe_offset);
    out.dst.push_back(reinterpret_cast<void *>(pe_dst + r.slot * pe));
    out.sizes.push_back(size_t(r.count) * pe);
    out.wire_rows += r.count;
  }
}
} // namespace lmc::host_dma
