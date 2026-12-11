// SPDX-License-Identifier: Apache-2.0
#include "indexer_c8.h"
#include "indexer_c8/kernel.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <c10/core/DeviceGuard.h>
#include <limits>
#include <type_traits>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace lmc {
IndexerC8State::IndexerC8State(torch::Tensor key, c10::optional<torch::Tensor> scale,
                             int64_t factor, c10::optional<torch::Tensor> mapping, int64_t logical_blocks)
    : keys(std::move(key)), scales(scale.value_or(torch::Tensor())),
      block_map(mapping.value_or(torch::Tensor())), slot_factor(factor) {
  TORCH_CHECK(keys.device().type() == c10::DeviceType::PrivateUse1 &&
                  (!scales.defined() || scales.device() == keys.device()),
              "C8 destinations must share one NPU device");
  const bool quantized = keys.scalar_type() == at::kChar;
  TORCH_CHECK(quantized ? scales.defined() && scales.scalar_type() == at::kHalf
                       : !scales.defined() && (keys.scalar_type() == at::kHalf || keys.scalar_type() == at::kBFloat16),
              "Indexer requires floating keys alone, or int8 keys and float16 scales");
  TORCH_CHECK(keys.dim() == 4 &&
                  keys.size(0) > 0 && keys.size(1) == 128 &&
                  keys.size(2) == 1 && keys.size(3) == 128 &&
                  keys.is_contiguous(),
              "Indexer destinations require contiguous PA_BSND storage");
  TORCH_CHECK((factor == 1 || (factor == 2 && quantized)) && keys.size(0) % factor == 0,
              "Invalid physical indexer block factor");
  TORCH_CHECK(!quantized || (scales.dim() == 4 &&
                  (logical_blocks ? scales.size(0) > 0 : scales.size(0) == keys.size(0)) && scales.size(1) == 128 &&
                  scales.size(2) == 1 && scales.size(3) == 1 && scales.is_contiguous()),
              "C8 destinations require paired contiguous PA_BSND storage");
  if (logical_blocks) {
    TORCH_CHECK(logical_blocks > 0 && block_map.defined() && factor == 1 &&
                block_map.device() == keys.device() && block_map.is_contiguous() &&
                block_map.dim() >= 2 && block_map.size(0) == (quantized ? 2 : 1),
                "Resident indexer requires one page map per cache plane");
    if (block_map.dim() == 2) {
      TORCH_CHECK(block_map.scalar_type() == at::kInt && block_map.size(1) == logical_blocks,
                  "Resident page lookup requires [planes, logical_blocks] int32 page IDs");
      slot_factor = 0;  // Independent K and scale rows in the shared dense lookup.
    } else {
      TORCH_CHECK(block_map.dim() == 3 && block_map.scalar_type() == at::kLong &&
                  block_map.size(1) > 0 && block_map.size(2) == 2 &&
                  logical_blocks % block_map.size(1) == 0, "Invalid resident page coefficients");
      slot_factor = -block_map.size(1);
    }
    cache_slots = logical_blocks * 128;
  } else {
    TORCH_CHECK(!block_map.defined() || (quantized && factor == 1 &&
                    block_map.device() == keys.device() && block_map.scalar_type() == at::kInt &&
                    block_map.dim() == 1 && block_map.numel() == keys.size(0) && block_map.is_contiguous()),
                "C8 block permutation must be a complete contiguous int32 vector on the cache device");
    cache_slots = keys.numel() / 128 / factor;
  }
  key_bytes = 128 * keys.element_size();
  const c10::OptionalDeviceGuard guard(keys.device());
  auto platform =
      platform_ascendc::PlatformAscendCManager::GetInstance(aclrtGetSocName());
  cores = std::max(1U, platform->GetCoreNumAiv());
}

IndexerC8GroupState::IndexerC8GroupState(std::vector<IndexerC8State> states)
    : layers(std::move(states)) {
  TORCH_CHECK(!layers.empty(), "C8 group must contain at least one layer");
  std::vector<int64_t> table(5 * layers.size());
  size_t i = 0;
  for (const auto &state : layers) {
    TORCH_CHECK(state.keys.device() == layers[0].keys.device() &&
                    state.cache_slots == layers[0].cache_slots,
                "C8 group layers must share device and slot capacity");
    table[i] = reinterpret_cast<int64_t>(state.keys.data_ptr());
    table[layers.size() + i] = state.scales.defined() ? reinterpret_cast<int64_t>(state.scales.data_ptr()) : 0;
    table[2 * layers.size() + i] = state.key_bytes;
    table[3 * layers.size() + i] = state.slot_factor;
    table[4 * layers.size() + i] = state.block_map.defined() ? reinterpret_cast<int64_t>(state.block_map.data_ptr()) : 0;
    max_key_bytes = std::max(max_key_bytes, state.key_bytes);
    ++i;
  }
  if (layers.size() > 1) {
    const c10::OptionalDeviceGuard guard(layers[0].keys.device());
    planes = torch::tensor(table, at::kLong).to(layers[0].keys.device());
  }
}

static uint32_t validate_transfer(
    const IndexerC8State &state, const torch::Tensor &packet_ptrs,
    const torch::Tensor &chunk_offsets, const torch::Tensor &chunk_counts,
    const torch::Tensor &slot_mapping, int64_t chunk_capacity, bool from_npu,
    bool fixed_chunks) {
  for (const auto *tensor : {&packet_ptrs, &chunk_offsets, &chunk_counts,
                            &slot_mapping}) {
    TORCH_CHECK(tensor->device() == state.keys.device() &&
                    (tensor->scalar_type() == at::kLong || tensor->scalar_type() == at::kInt) && tensor->dim() == 1 &&
                    tensor->is_contiguous(),
                "C8 copy metadata must be contiguous int32/int64 vectors on the cache device");
  }
  TORCH_CHECK(packet_ptrs.scalar_type() == at::kLong &&
                  chunk_offsets.scalar_type() == chunk_counts.scalar_type(),
              "C8 pointers must be int64; offsets and counts must share a dtype");
  const int64_t chunks = packet_ptrs.numel();
  TORCH_CHECK(fixed_chunks || (chunk_offsets.numel() == chunks && chunk_counts.numel() == chunks),
              "C8 pointer, offset and count vectors must have equal lengths");
  TORCH_CHECK(chunk_capacity > 0 &&
                  chunk_capacity <= std::numeric_limits<int32_t>::max(),
              "C8 chunk capacity is out of range");
  if (!chunks) return 0;
  TORCH_CHECK(!fixed_chunks ||
                  (slot_mapping.numel() + chunk_capacity - 1) / chunk_capacity == chunks,
              "C8 fixed chunks do not cover the slot mapping");
  const int64_t tiles = (chunk_capacity + 127) / 128;
  TORCH_CHECK(chunks <= std::numeric_limits<int64_t>::max() / tiles,
              "C8 transfer grid is too large");
  const auto cores = static_cast<uint32_t>(std::min<int64_t>(state.cores, chunks * tiles));
  return cores;
}

namespace {
// Task-queue slot replacement can destroy a handler under the enqueue mutex.
// It must never release Tensor storage there (allocator events re-enter it).
// Prepared states/request owners and stream records retain the actual buffers.
struct IndexerC8Launch {
  uint32_t cores;
  void *stream, *keys, *scales, *packets, *offsets, *counts, *slots;
  void *block_map;
  int64_t chunks, capacity, slot_count, cache_slots;
  bool from_npu, metadata_int64, slots_int64, fixed_chunks;
  int64_t layers, key_bytes, slot_factor;

  int operator()() const {
    launch_indexer_c8_transfer(
        cores, stream, keys, scales, packets, offsets, counts, slots,
        chunks, capacity, slot_count, cache_slots, from_npu, metadata_int64,
        slots_int64, fixed_chunks, layers, key_bytes, slot_factor, block_map);
    return 0;
  }
};
static_assert(std::is_trivially_copyable<IndexerC8Launch>::value,
              "Queued C8 launch must not own tensor storage");
} // namespace

void indexer_c8_transfer_prepared(
    const IndexerC8State &state, const torch::Tensor &packet_ptrs,
    const torch::Tensor &chunk_offsets, const torch::Tensor &chunk_counts,
    const torch::Tensor &slot_mapping, int64_t chunk_capacity, bool from_npu,
    bool fixed_chunks) {
  const auto cores = validate_transfer(state, packet_ptrs, chunk_offsets,
      chunk_counts, slot_mapping, chunk_capacity, from_npu, fixed_chunks);
  if (!cores) return;
  const auto chunks = packet_ptrs.numel();
  const c10::OptionalDeviceGuard guard(state.keys.device());
  const auto stream = c10_npu::getCurrentNPUStream().stream();
  at_npu::native::OpCommand cmd;
  cmd.Name("indexer_c8_transfer_prepared");
  cmd.SetCustomHandler(IndexerC8Launch{
      cores, stream, state.keys.data_ptr(),
      state.scales.defined() ? state.scales.data_ptr() : nullptr,
      packet_ptrs.data_ptr(), chunk_offsets.data_ptr(), chunk_counts.data_ptr(),
      slot_mapping.data_ptr(), state.block_map.defined() ? state.block_map.data_ptr() : nullptr,
      chunks, chunk_capacity, slot_mapping.numel(),
      state.cache_slots, from_npu, chunk_offsets.scalar_type() == at::kLong,
      slot_mapping.scalar_type() == at::kLong, fixed_chunks, 1,
      state.key_bytes, state.slot_factor});
  cmd.Run();
}

void indexer_c8_group_transfer_prepared(
    const IndexerC8GroupState &state, const torch::Tensor &packet_ptrs,
    const torch::Tensor &chunk_offsets, const torch::Tensor &chunk_counts,
    const torch::Tensor &slot_mapping, int64_t chunk_capacity, bool from_npu,
    bool fixed_chunks) {
  const int64_t layers = state.layers.size();
  TORCH_CHECK(packet_ptrs.dim() == 2 && packet_ptrs.size(0) == layers &&
                  packet_ptrs.is_contiguous(),
              "C8 group pointers must have shape [layers, chunks]");
  const auto &first = state.layers[0];
  const auto cores = validate_transfer(first, packet_ptrs[0], chunk_offsets,
      chunk_counts, slot_mapping, chunk_capacity, from_npu, fixed_chunks);
  if (!cores) return;
  const auto chunks = packet_ptrs.size(1);
  const int64_t tiles = (chunk_capacity + 127) / 128;
  TORCH_CHECK(chunks * tiles <= std::numeric_limits<int64_t>::max() / layers,
              "C8 group transfer grid is too large");
  const auto group_cores = static_cast<uint32_t>(std::min<int64_t>(first.cores, layers * chunks * tiles));
  const c10::OptionalDeviceGuard guard(first.keys.device());
  const auto stream = c10_npu::getCurrentNPUStream().stream();
  at_npu::native::OpCommand cmd;
  cmd.Name("indexer_c8_group_transfer_prepared");
  cmd.SetCustomHandler(IndexerC8Launch{
      group_cores, stream,
      layers > 1 ? state.planes.data_ptr() : first.keys.data_ptr(),
      first.scales.defined() ? first.scales.data_ptr() : nullptr,
      packet_ptrs.data_ptr(), chunk_offsets.data_ptr(), chunk_counts.data_ptr(),
      slot_mapping.data_ptr(), first.block_map.defined() ? first.block_map.data_ptr() : nullptr,
      chunks, chunk_capacity, slot_mapping.numel(),
      first.cache_slots, from_npu, chunk_offsets.scalar_type() == at::kLong,
      slot_mapping.scalar_type() == at::kLong, fixed_chunks, layers,
      state.max_key_bytes, first.slot_factor});
  cmd.Run();
}
} // namespace lmc
