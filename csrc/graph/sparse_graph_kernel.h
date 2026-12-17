// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace lmc {
constexpr int32_t kPieceFields = 4;
void launch_host_dma_scatter(void *stream, int cores, bool wide, uint8_t *stage, uint8_t *slots,
                             uint8_t *k, uint8_t *pe, int32_t n, int32_t kb, int32_t pb, int64_t cap);
void launch_sparse_copy_plan(void *stream, uint8_t *counts, uint8_t *dense, uint8_t *limits,
                             uint8_t *plan, int32_t requests, int32_t stride, int32_t width,
                             int32_t pieces, int32_t cores);
// All data pointers are fixed at capture. Counts, limits and both plane pointer
// tables are device inputs, including the physical PE offset of a partial tail.
void launch_sparse_graph_piece(
    uint32_t cores, void *stream, bool selected_int64, bool slots_int64,
    uint8_t *k, uint8_t *pe, uint8_t *slots, uint8_t *selected,
    uint8_t *counts, uint8_t *ptrs, uint8_t *limits,
    int32_t chunk_size, int32_t chunks_per_request, int32_t requests,
    int32_t row_width, int32_t count_stride, int32_t k_bytes,
    int32_t pe_bytes, int64_t destination_slots, int32_t piece, int32_t pieces, uint8_t *plan = nullptr,
    bool tp_packet = false);

void launch_prompt_prewarm(uint32_t cores, void *stream, uint8_t *metadata,
                          int32_t layers, int32_t runs, int32_t chunks,
                          int32_t chunk_size, int32_t k_bytes, int32_t pe_bytes);
} // namespace lmc
