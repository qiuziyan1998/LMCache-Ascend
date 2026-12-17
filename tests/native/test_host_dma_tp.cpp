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
  std::vector<int> order(n), loads(world), expected_owner(n, -1);
  std::iota(order.begin(), order.end(), 0);
  auto count = [&](int lane) { return header[lane * ring_header_stride]; };
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return count(a) > count(b); });
  size_t expected_runs = 0;
  for (int lane : order) {
    if (!count(lane)) continue;
    const int owner = std::min_element(loads.begin(), loads.end()) - loads.begin();
    loads[owner] += count(lane);
    expected_owner[lane] = owner;
    expected_runs += 1 + (header[lane * ring_header_stride + 1] + count(lane) > slots);
  }
  std::vector<uint8_t> wire(total * (k + pe) + std::count(loads.begin(), loads.end(), 0) * 64, 0xfe);
  TpWire layout;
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
      assert(plan_tp_ring(rows, runs, layout, ids.data(), header.data(), n, width, k, pe, r, world, total, (n+1)*slots));
      assert(rows.size() == size_t(loads[r]) && runs.size() == expected_runs && runs.size() <= 2 * n);
      assert(retry_indexer_rows(header.data(), n, r, world) == loads[r]);
      TpRowLog trace;
      trace.publish(total, rows.size(), false);
      uint32_t logical, local;
      bool fallback;
      assert(trace.read(1, logical, local, fallback) && !fallback);
      assert(logical == total && local == rows.size());
      assert(layout.bytes[r] == (loads[r] ? loads[r] * (k + pe) : 64));
      assert(layout.offsets[world-1] + layout.bytes[world-1] == wire.size());
      size_t pos = 0;
      for (int lane : order) if (expected_owner[lane] == r) {
        for (int col = 0; col < count(lane); ++col, ++pos)
          assert(rows[pos].lane == lane && rows[pos].flat == lane * width + col);
      }
      assert(pos == rows.size());
      wire_rows += rows.size();
      if (rows.empty()) continue;
      auto start = wire.data() + layout.offsets[r];
      const int packed = pack_planes_range(start, start + rows.size() * k, valid.data(), rows, 0, rows.size(),
                                           addresses.data(), k, pe, (n + 1) * slots);
      assert(size_t(packed) == rows.size());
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

static void check_owners(const std::vector<int> &counts, int world) {
  const int n = counts.size();
  constexpr int width = 4096, slots = 5120;
  std::vector<int32_t> header(n * ring_header_stride), ids(n * width);
  std::vector<int> order(n), loads(world), owner(n, -1);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return counts[a] > counts[b]; });
  for (int i : order) {
    auto h = header.data() + i * ring_header_stride;
    h[0] = counts[i]; h[1] = slots - 1; h[2] = 1 + i; h[3] = h[5] = slots;
    if (!counts[i]) continue;
    owner[i] = std::min_element(loads.begin(), loads.end()) - loads.begin();
    loads[owner[i]] += counts[i];
  }
  const size_t total = std::accumulate(counts.begin(), counts.end(), size_t(0));
  TpWire layout;
  std::vector<Row> rows;
  std::vector<TpRun> runs;
  for (int r = 0; r < world; ++r) {
    assert(plan_tp_ring(rows, runs, layout, ids.data(), header.data(), n, width,
                        1024, 128, r, world, total, (n + 1) * slots));
    assert(rows.size() == size_t(loads[r]) && runs.size() <= size_t(2 * n));
    assert(rows.size() <= size_t((n + world - 1) / world * width));
    for (const auto &row : rows) assert(owner[row.lane] == r);
  }
  assert(layout.uniform == (*std::max_element(loads.begin(), loads.end()) ==
                             *std::min_element(loads.begin(), loads.end())));
  if (world == 4 && total == 1280) {
    std::printf("loads=%d/%d/%d/%d, rows=%zu, ring_runs=%zu, bytes=%llu\n",
                loads[0], loads[1], loads[2], loads[3], total, runs.size(),
                (unsigned long long)(layout.offsets[3] + layout.bytes[3]));
  }
}

int main() {
  TpRowLog history;
  uint32_t total, assigned;
  bool fallback;
  assert(!history.read(1, total, assigned, fallback));
  for (uint32_t r = 1; r <= 80; ++r) {
    history.publish(r * 4, r, r % 3 == 0);
    if (r < 4) continue;
    assert(history.read(r - 3, total, assigned, fallback));
    assert(total == (r - 3) * 4 && assigned == r - 3 && fallback == (r % 3 == 0));
  }
  assert(!history.read(1, total, assigned, fallback));
  assert(!history.read(81, total, assigned, fallback));
  check_owners({700, 300, 180, 100}, 4);
  check_owners(std::vector<int>(16, 80), 4);
  std::vector<int> skew(16, 32);
  skew[0] = 800;
  check_owners(skew, 4);
  for (int world : {2, 3, 4, 8}) {
    for (int n : {1, 3, 5, 15, 16, 17, 35, 65, 256, 1024}) {
      std::vector<int> sizes(n, 4096);
      if (n < 36) check_owners(sizes, world);
      for (int i = 0; i < n; ++i) sizes[i] = i * 53 % 81;
      check_owners(sizes, world);
    }
    for (int trial = 0; trial < 128; ++trial) verify(world, trial);
  }
  std::puts("PASS TP2/3/4/8, 512 groups x 4 layers, exact K/PE, holes, tails, wraps, zero and skew");
}
