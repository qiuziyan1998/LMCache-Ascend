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

int main() {
  for (int pattern=0; pattern<3; ++pattern)
    for (bool holes : {false,true})
      for (bool all_hit : {false,true}) {
        check<int32_t>(pattern,holes,all_hit);
        check<int64_t>(pattern,holes,all_hit);
      }
  std::puts("PASS 24 direct DMA layouts: 4096 rows, scattered/adjacent/shuffled slots, missing pages, duplicates, zero misses, untouched KV");
}
