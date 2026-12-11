// SPDX-License-Identifier: Apache-2.0
#include "sparse_graph_kernel.h"
#include "kernel_operator.h"

namespace {
constexpr int32_t kTileBytes = 16384;

class PromptPrewarmCopy {
public:
  __aicore__ inline void Run(GM_ADDR metadata, int32_t layers, int32_t runs,
                             int32_t chunks, int32_t chunk_size,
                             int32_t k_bytes, int32_t pe_bytes) {
    // First L rows: chunk-pointer table address, K destination, PE destination,
    // physical final-chunk length. Remaining rows: chunk, offset, slot, count.
    auto *table = reinterpret_cast<__gm__ int64_t *>(metadata);
    pipe_.InitBuffer(queue_, 2, kTileBytes);
    // Every (layer, run) owns disjoint physical rows in both planes.
    for (int64_t task = AscendC::GetBlockIdx(); task < int64_t(layers) * runs;
         task += AscendC::GetBlockNum()) {
      auto *layer = table + (task % layers) * 4;
      auto *run = table + (layers + task / layers) * 4;
      const int64_t chunk = run[0], offset = run[1], slot = run[2], rows = run[3];
      auto *ptrs = reinterpret_cast<__gm__ uint64_t *>(layer[0]);
      const uint64_t src = ptrs[chunk];
      const int64_t capacity = chunk == chunks - 1 ? layer[3] : chunk_size;
      Copy(src + offset * k_bytes, uint64_t(layer[1]) + slot * k_bytes, rows * k_bytes);
      Copy(src + capacity * k_bytes + offset * pe_bytes,
           uint64_t(layer[2]) + slot * pe_bytes, rows * pe_bytes);
    }
  }

private:
  __aicore__ inline void Copy(uint64_t source, uint64_t destination, int64_t bytes) {
    // Host-validated plane widths and all resulting lengths are multiples of 32.
    for (int64_t start = 0; start < bytes; start += kTileBytes) {
      const int32_t size = bytes - start < kTileBytes ? bytes - start : kTileBytes;
      AscendC::GlobalTensor<int8_t> src, dst;
      src.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(source + start), size);
      dst.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(destination + start), size);
      auto tile = queue_.AllocTensor<int8_t>();
      AscendC::DataCopy(tile, src, size);
      queue_.EnQue(tile);
      tile = queue_.DeQue<int8_t>();
      AscendC::DataCopy(dst, tile, size);
      queue_.FreeTensor(tile);
    }
  }
  AscendC::TPipe pipe_;
  AscendC::TQueBind<AscendC::QuePosition::VECIN, AscendC::QuePosition::VECOUT, 2> queue_;
};
} // namespace

extern "C" __global__ __aicore__ void prompt_prewarm_copy(
    GM_ADDR metadata, int32_t layers, int32_t runs, int32_t chunks,
    int32_t chunk_size, int32_t k_bytes, int32_t pe_bytes) {
  PromptPrewarmCopy copy;
  copy.Run(metadata, layers, runs, chunks, chunk_size, k_bytes, pe_bytes);
}

namespace lmc {
void launch_prompt_prewarm(uint32_t cores, void *stream, uint8_t *metadata,
                          int32_t layers, int32_t runs, int32_t chunks,
                          int32_t chunk_size, int32_t k_bytes, int32_t pe_bytes) {
  prompt_prewarm_copy<<<cores, nullptr, stream>>>(
      metadata, layers, runs, chunks, chunk_size, k_bytes, pe_bytes);
}
} // namespace lmc
