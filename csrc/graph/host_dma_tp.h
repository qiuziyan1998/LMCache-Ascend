// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "host_dma_direct.h"
#include "tp_request_plan.h"
#include <array>
#include <atomic>

namespace lmc::host_dma {
// One writer (the DMA job) and one asynchronous log reader. Both counters
// carry the replay number so a delayed reader never reports another replay.
class TpRowLog {
  struct Slot {
    std::atomic<uint64_t> logical{0}, assigned{0};
  };
  std::array<Slot, 16> slots{};  // Logger permits four outstanding live forwards.
  uint32_t next = 0;
public:
  void publish(uint32_t total, uint32_t local, bool fallback) {
    auto &slot = slots[next % slots.size()];
    const auto tag = uint64_t(++next) << 32;
    slot.logical.store(tag | total, std::memory_order_relaxed);
    slot.assigned.store(tag | (uint64_t(local) << 1) | fallback, std::memory_order_release);
  }

  bool read(uint32_t replay, uint32_t &total, uint32_t &local, bool &fallback) const {
    const auto &slot = slots[(replay - 1) % slots.size()];
    const auto assigned = slot.assigned.load(std::memory_order_acquire);
    const auto logical = slot.logical.load(std::memory_order_relaxed);
    if (!replay || (assigned >> 32) != replay || (logical >> 32) != replay) return false;
    total = uint32_t(logical);
    local = uint32_t(assigned) >> 1;
    fallback = assigned & 1;
    return true;
  }
};

// Only a divergent group skips plan_tp_ring. Its indexer already fetched
// the assigned shard before the retry, so include those extra host reads.
inline int retry_indexer_rows(const int32_t *headers, int lanes, int rank, int world) {
  TpRequestPlan plan;
  plan.size = 0;
  for (int i = 0; i < lanes; ++i) plan.add(i, headers[i * ring_header_stride]);
  plan.sort(world);
  for (int i = 0; i < plan.size; ++i) plan.assign(i, world);
  return plan.load[rank];
}

struct TpWire {
  uint64_t bytes[kTpMaxRanks], offsets[kTpMaxRanks];
  bool uniform;

  void set(const int32_t *rows, int world, int row_bytes) {
    uint64_t end = 0;
    uniform = true;
    for (int r = 0; r < world; ++r) {
      // Keep empty ranks in the collective with one zero cache line.
      // All-empty groups bypass HCCL altogether.
      bytes[r] = rows[r] ? uint64_t(rows[r]) * row_bytes : 64;
      offsets[r] = end;
      end += bytes[r];
      uniform &= bytes[r] == bytes[0];
    }
  }
};

struct TpRun {
  size_t k_offset, pe_offset;
  int64_t slot;
  int count;
};

// A whole request belongs to one rank. Only a ring wrap can split its D2D write.
inline bool plan_tp_ring(std::vector<Row> &rows, std::vector<TpRun> &runs, TpWire &wire,
                         const int32_t *ids, const int32_t *headers, int lanes, int width,
                         int k, int pe, int rank, int world, size_t total, int64_t slot_capacity) {
  rows.clear();
  runs.clear();
  if (world < 2 || world > kTpMaxRanks || rank < 0 || rank >= world ||
      lanes <= 0 || lanes > kTpMaxRequests || width <= 0 || width > 32768) return false;
  TpRequestPlan plan;
  plan.size = 0;
  for (int lane = 0; lane < lanes; ++lane) {
    const int count = headers[lane * ring_header_stride];
    if (count < 0 || count > width) return false;
    plan.add(lane, count);
  }
  plan.sort(world);
  uint8_t owner[kTpMaxRequests];
  for (int i = 0; i < plan.size; ++i) owner[i] = static_cast<uint8_t>(plan.assign(i, world));
  wire.set(plan.load, world, k + pe);
  // At each placement at least one rank has received no more than
  // floor((lanes - 1) / world) requests, each at most width rows.
  const int max_rows = ((lanes + world - 1) / world) * width;
  int32_t used[kTpMaxRanks]{};
  size_t planned = 0;
  for (int i = 0; i < plan.size; ++i) {
    const int lane = plan.lane(i), r = owner[i], count = plan.rows(i);
    const auto *h = headers + lane * ring_header_stride;
    const int cursor = h[1], capacity = h[5] ? h[5] : 2 * width;
    if (capacity < width || capacity > 32768 || cursor < 0 || cursor >= capacity ||
        h[2] <= 0 || h[3] <= 0 || plan.load[r] > max_rows) return false;
    const int64_t base = int64_t(h[2]) * h[3];
    const int tail = std::min(count, capacity - cursor);
    if (base + cursor > slot_capacity - tail) return false;
    const size_t src_k = wire.offsets[r] + size_t(used[r]) * k;
    const size_t src_pe = wire.offsets[r] + size_t(plan.load[r]) * k + size_t(used[r]) * pe;
    runs.push_back({src_k, src_pe, base + cursor, tail});
    if (tail < count)
      runs.push_back({src_k + size_t(tail) * k, src_pe + size_t(tail) * pe, base, count - tail});
    if (rank == r) {
      for (int col = 0; col < count; ++col) {
        const int flat = lane * width + col;
        if (ids[flat] < 0) return false;
        rows.push_back({lane, flat, ids[flat], base + (col < tail ? cursor + col : col - tail)});
      }
    }
    used[r] += count;
    planned += count;
  }
  return planned == total && rows.size() == size_t(plan.load[rank]);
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
