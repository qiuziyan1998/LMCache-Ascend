// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "host_dma_pack.h"

namespace lmc::host_dma {
struct DirectBatch {
  std::vector<void *> src, dst;
  std::vector<size_t> sizes;
  size_t wire_rows = 0;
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
