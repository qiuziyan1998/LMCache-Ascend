// SPDX-License-Identifier: Apache-2.0
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../../csrc/graph/host_dma_direct.h"
#include <cassert>
#include <cstdio>
#include <numeric>

using namespace lmc::host_dma;

template <class Slot>
void check(int pattern, bool holes, bool all_hit) {
  constexpr int lanes = 4, width = 1024, n = lanes * width, capacity = 2*n+8;
  constexpr int k_bytes = 1024, pe_bytes = 128, chunk = 128;
  std::vector<int32_t> ids(n), counts(lanes, all_hit ? 0 : width);
  std::vector<Slot> slots(n);
  for (int i = 0; i < n; ++i) {
    const int token = (i * 347) % n;
    ids[i] = token;
    slots[i] = pattern == 0 ? i : pattern == 1 ? 2 * (n-i) : (i * 1013) % n;
  }
  if (holes) {
    slots[2] = -1;
    slots[7] = capacity;
    ids[13] = -1;
    ids[25] = n;
    ids[21] = ids[20];
    slots[21] = slots[20]; // two identical candidates for one physical slot
  }
  std::vector<uint8_t> source(n * (k_bytes+pe_bytes));
  std::vector<int64_t> table(2 + 2*n/chunk);
  table[0] = n; table[1] = chunk;
  for (int t=0; t<n; ++t) {
    const int block = t/chunk, offset = t%chunk;
    uint8_t *k = source.data()+block*chunk*(k_bytes+pe_bytes), *pe = k+chunk*k_bytes;
    table[2+2*block] = (intptr_t)k;
    table[3+2*block] = (intptr_t)pe;
    for (int j=0; j<k_bytes; ++j) k[offset*k_bytes+j] = (t * 37 + j) % 251;
    for (int j=0; j<pe_bytes; ++j) pe[offset*pe_bytes+j] = (t * 41 + j) % 241;
  }
  std::vector<uintptr_t> tables(lanes, (uintptr_t)table.data());
  if (holes) tables[2] = 0;
  std::vector<uint8_t> k(capacity*k_bytes,0xa5), pe(capacity*pe_bytes,0x5a), expected_k=k, expected_pe=pe;
  std::vector<bool> touched(capacity);
  for (int i=0; i<n; ++i) {
    const int t=ids[i];
    if (!counts[i/width] || !tables[i/width] || t<0 || t>=n || slots[i]<0 || slots[i]>=capacity) continue;
    touched[slots[i]]=true;
    for (int j=0; j<k_bytes; ++j) expected_k[slots[i]*k_bytes+j]=(t*37+j)%251;
    for (int j=0; j<pe_bytes; ++j) expected_pe[slots[i]*pe_bytes+j]=(t*41+j)%241;
  }
  std::vector<Row> rows;
  select_rows(rows,ids.data(),counts.data(),lanes,width);
  order_by_slot(rows,slots.data());
  std::vector<uint8_t> packet(n*(k_bytes+pe_bytes)), valid(n);
  for (int thread=0; thread<16; ++thread)
    pack_planes_range(packet.data(), packet.data()+rows.size()*k_bytes, valid.data(), rows,
                      rows.size()*thread/16,rows.size()*(thread+1)/16,tables.data(),k_bytes,pe_bytes,capacity);
  DirectBatch batch;
  assert(batch.prepare(rows,valid.data(),packet.data(),(uintptr_t)k.data(),(uintptr_t)pe.data(),k_bytes,pe_bytes));
  for (size_t i=batch.sizes.size(); i-- > 0;)
    std::memcpy(batch.dst[i],batch.src[i],batch.sizes[i]);
  assert(k == expected_k && pe == expected_pe);
  assert(std::accumulate(batch.sizes.begin(),batch.sizes.end(),size_t{0}) ==
         size_t(std::count(touched.begin(),touched.end(),true))*(k_bytes+pe_bytes));
  if (!holes && !all_hit) assert(batch.sizes.size() == (pattern == 1 ? 2*n : 2));
  if (holes && !all_hit) {
    const auto dup = std::find_if(rows.begin(), rows.end(), [](const Row &row) { return row.flat == 21; });
    assert(dup != rows.end());
    packet[(dup - rows.begin()) * k_bytes] ^= 1;
    assert(!batch.prepare(rows,valid.data(),packet.data(),(uintptr_t)k.data(),(uintptr_t)pe.data(),k_bytes,pe_bytes));
  }
}

void check_ring(int capacity) {
  constexpr int lanes=16, width=4096, block=128, k=64, pe=32;
  const int stride = (capacity + block - 1) / block * block;
  const int cap = block + lanes * stride;
  constexpr int history=8192;
  std::vector<uint8_t> source(history*(k+pe)), dstk(cap*k,0xa5), dstpe(cap*pe,0x5a);
  int64_t table[] = {history, history, (intptr_t)source.data(), (intptr_t)(source.data()+history*k)};
  std::vector<uintptr_t> tables(lanes,(uintptr_t)table);
  for (int i=0; i<history; ++i) {
    std::fill_n(source.data()+i*k,k,(i*37)%251);
    std::fill_n(source.data()+history*k+i*pe,pe,(i*41)%241);
  }
  std::vector<uint8_t> expected_k=dstk, expected_pe=dstpe, packed(lanes*width*(k+pe)), valid(lanes*width);
  std::vector<int32_t> ids(lanes*width), header(lanes*ring_header_stride);
  std::vector<Row> rows;
  std::vector<RingRange> ranges;
  DirectBatch batch;
  for (int step=0; step<24; ++step) {
    const auto prior_k = expected_k, prior_pe = expected_pe;
    int expected_ranges=0, transferred=0;
    for (int r=0; r<lanes; ++r) {
      int *h=&header[r*ring_header_stride];
      const int n = step%5 ? (r*97+step*11)%(width+1) : 0;
      const int cursor = (r%2 ? capacity-7 : step*57)%capacity;
      h[0]=n; h[1]=cursor; h[2]=1+r*stride/block; h[3]=block;
      h[5] = capacity == 2*width ? 0 : capacity;
      expected_ranges += n ? 1+(cursor+n > capacity) : 0;
      transferred += n;
      for (int i=0; i<n; ++i) {
        const int token = ids[r*width+i] = (r+step+i*127)%history;
        const int dst = block+r*stride+(cursor+i)%capacity;
        std::fill_n(expected_k.data()+dst*k,k,(token*37)%251);
        std::fill_n(expected_pe.data()+dst*pe,pe,(token*41)%241);
      }
    }
    assert(select_ring_rows(rows,ranges,ids.data(),header.data(),lanes,width));
    assert(ranges.size()==size_t(expected_ranges) && rows.size()==size_t(transferred));
    assert(pack_planes_range(packed.data(),packed.data()+rows.size()*k,valid.data(),rows,0,
                             rows.size(),tables.data(),k,pe,cap)==transferred);
    for (int streams : {1, 2, 4, 8}) {
      dstk = prior_k;
      dstpe = prior_pe;
      std::vector<RingQueue> queues(streams);
      if (streams == 1) queues[0].ranges = ranges;
      else assign_ring_streams(ranges, queues);
      size_t descriptors = 0, rows_sent = 0;
      for (const auto &queue : queues) {
        batch.prepare_ring(queue.ranges, rows.size(), packed.data(), (uintptr_t)dstk.data(),
                           (uintptr_t)dstpe.data(), k, pe);
        descriptors += batch.sizes.size();
        rows_sent += batch.wire_rows;
        if (streams > 1) assert(batch.wire_rows == size_t(queue.rows));
        for (size_t i=batch.sizes.size(); i-- > 0;) std::memcpy(batch.dst[i],batch.src[i],batch.sizes[i]);
      }
      assert(descriptors == size_t(2*expected_ranges) && rows_sent == rows.size());
      assert(dstk == expected_k && dstpe == expected_pe);
    }
  }
  header[0]=width+1;
  assert(!select_ring_rows(rows,ranges,ids.data(),header.data(),lanes,width));
}

void check_assignment() {
  std::vector<RingQueue> queues(4);
  std::vector<RingRange> ranges;
  for (int count : {150, 300, 50, 200, 500, 400, 100, 180})
    ranges.push_back({ranges.size(), int64_t(100 + ranges.size()), count});
  assign_ring_streams(ranges, queues);
  assert(queues[0].rows == 500 && queues[1].rows == 450 && queues[2].rows == 450 && queues[3].rows == 480);
  // Even a run larger than the other three queues combined remains intact.
  ranges = {{0, 123, 4096}, {4096, 7000, 1}};
  assign_ring_streams(ranges, queues);
  assert(queues[0].ranges.size() == 1 && queues[0].ranges[0].count == 4096);
  assert(queues[1].rows == 1 && queues[2].ranges.empty() && queues[3].ranges.empty());
  ranges.clear();
  assign_ring_streams(ranges, queues);
  for (const auto &q : queues) assert(!q.rows && q.ranges.empty());
  std::puts("PASS intact largest-first ring runs, balanced loads, empty and highly skewed reuse");
}

int main() {
  check_assignment();
  for (int capacity : {4096, 4113, 5120, 6144, 8192, 10003, 32768}) check_ring(capacity);
  std::puts("PASS ring DMA range and byte parity: 16 lanes, width 4096, scattered source tokens, untouched slots");
  for (int pattern=0; pattern<3; ++pattern)
    for (bool holes : {false,true})
      for (bool all_hit : {false,true}) {
        check<int32_t>(pattern,holes,all_hit);
        check<int64_t>(pattern,holes,all_hit);
      }
  std::puts("PASS 24 direct DMA layouts: 4096 rows, scattered/adjacent/shuffled slots, missing pages, duplicates, zero misses, untouched KV");
}
