// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// The indexer kernel and the host packer must independently derive the same
// owners and packet order. No extra plan transfer or device barrier is needed.
#ifndef LMC_TP_INLINE
#define LMC_TP_INLINE inline
#endif

namespace lmc {
constexpr int kTpMaxRanks = 64;
constexpr int kTpMaxRequests = 1024;

struct TpRequestPlan {
  // Descending count, then ascending request index. Only live lanes are sorted.
  // The ring header bounds the count to 32768.
  uint32_t keys[kTpMaxRequests];
  int32_t load[kTpMaxRanks];
  int32_t size;

  LMC_TP_INLINE void add(int lane, int count) {
    if (count > 0) keys[size++] = (uint32_t(count) << 16) | (0xffffu - lane);
  }
  LMC_TP_INLINE int lane(int i) const { return 0xffffu - (keys[i] & 0xffffu); }
  LMC_TP_INLINE int rows(int i) const { return keys[i] >> 16; }

  LMC_TP_INLINE void sort(int world) {
    for (int r = 0; r < world; ++r) load[r] = 0;
    // A single insertion pass for common decode batches. Gap passes keep
    // the number of shifted keys small for larger graphs.
    int gap = 1;
    if (size > 32) {
      while (gap < size / 3) gap = 3 * gap + 1;
    }
    for (; gap > 0; gap /= 3) {
      for (int i = gap; i < size; ++i) {
        const auto key = keys[i];
        int j = i;
        while (j >= gap && key > keys[j - gap]) {
          keys[j] = keys[j - gap];
          j -= gap;
        }
        keys[j] = key;
      }
    }
  }
  LMC_TP_INLINE int assign(int i, int world) {
    int owner = 0;
    for (int r = 1; r < world; ++r)
      if (load[r] < load[owner]) owner = r;
    load[owner] += rows(i);
    return owner;
  }
};
} // namespace lmc

#undef LMC_TP_INLINE
