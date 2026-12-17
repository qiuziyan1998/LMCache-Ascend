// SPDX-License-Identifier: Apache-2.0
// Standalone CPU test of the production TP packet planner and ring destinations.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../../csrc/graph/host_dma_tp.h"
#include <cassert>
#include <cstdio>
#include <numeric>

using namespace lmc::host_dma;

static void verify(int world, int trial) {
  constexpr int n = 16, width = 128, slots = 160, k = 64, pe = 32;
  std::vector<int32_t> ids(n * width, -1), header(n * ring_header_stride);
  size_t total = 0;
  for (int i = 0; i < n; ++i) {
    auto h = header.data() + i * ring_header_stride;
    h[0] = trial <= world ? (i == 7 ? trial : 0)
           : trial == world + 1 ? 80 : trial == world + 2 ? width : (trial * (i + 5) * 7) % (width + 1);
    h[1] = (trial + i) % 2 ? slots - 1 : trial % slots;
    h[2] = 1 + i;
    h[3] = h[5] = slots;
    for (int col = 0; col < h[0]; ++col) ids[i * width + col] = (i + 7 * col + trial) % width;
    total += h[0];
  }
  const size_t stride = (total + world - 1) / world * (k + pe);
  std::vector<uint8_t> wire(world * stride, 0xfe);
  std::vector<uint8_t> memory(n * width * (k + pe)), valid(n * width);
  std::vector<int64_t> desc(4 * n);
  std::vector<uintptr_t> addresses(n);
  std::vector<Row> rows;
  std::vector<TpRun> runs;
  for (int i = 0; i < n; ++i) {
    auto block = memory.data() + i * width * (k + pe);
    auto d = desc.data() + i * 4;
    d[0] = d[1] = width;
    d[2] = uintptr_t(block);
    d[3] = uintptr_t(block + k * width);
    addresses[i] = uintptr_t(d);
  }
  for (int layer = 0; layer < 4; ++layer) {
    for (size_t i = 0; i < memory.size(); ++i) memory[i] = (i * 13 + i / 411 + 29 * layer) % 251;
    size_t wire_rows = 0;
    for (int r = 0; r < world; ++r) {
      assert(plan_tp_ring(rows, runs, ids.data(), header.data(), n, width, k, pe, r, world, total, (n+1)*slots));
      const auto shard = TpSlice(total, world, r);
      assert(rows.size() == shard.rows && shard.first == wire_rows && runs.size() <= size_t(2*n + world-1));
      wire_rows += rows.size();
      if (rows.empty()) continue;
      auto start = wire.data() + r * stride;
      const int packed = pack_planes_range(start, start + rows.size() * k, valid.data(), rows, 0, rows.size(),
                                           addresses.data(), k, pe, (n + 1) * slots);
      assert(size_t(packed) == shard.rows);
    }
    assert(wire_rows == total);
    std::vector<uint8_t> a((n+1)*slots*k, 0xff), b((n+1)*slots*pe, 0xff);
    auto want_k = a, want_pe = b;
    for (int i = 0; i < n; ++i) {
      auto h = header.data() + i * ring_header_stride;
      for (int j = 0; j < h[0]; ++j) {
        const int slot = (i + 1) * slots + (h[1] + j) % slots;
        const int t = ids[i * width + j];
        auto base = memory.data() + i * width * (k + pe);
        std::memcpy(want_k.data() + slot * k, base + t*k, k);
        std::memcpy(want_pe.data() + slot * pe, base + width*k + t*pe, pe);
      }
    }
    DirectBatch batch;
    tp_destinations(batch, runs, wire.data(), uintptr_t(a.data()), uintptr_t(b.data()), k, pe);
    assert(batch.wire_rows == total);
    for (auto j = batch.sizes.size(); j--;) {
      assert(static_cast<uint8_t *>(batch.src[j]) + batch.sizes[j] <= wire.data() + wire.size());
      std::memcpy(batch.dst[j], batch.src[j], batch.sizes[j]);
    }
    assert(a == want_k && b == want_pe);
  }
}

int main() {
  for (int world : {2, 3, 4, 8}) {
    for (int trial = 0; trial < 128; ++trial) verify(world, trial);
  }
  std::puts("PASS TP2/3/4/8, 512 groups x 4 layers, exact K/PE, holes, tails, wraps, zero and skew");
}
