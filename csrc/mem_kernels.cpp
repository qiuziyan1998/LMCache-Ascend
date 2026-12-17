#include "mem_kernels.h"
#include "graph/sparse_graph_kernel.h"
#include "graph/tp_request_plan.h"
#include "graph/sparse_prefetch_gate.h"
#include "common/slow_path_diagnostics.h"
#include "tiling/platform/platform_ascendc.h"
#include "utils.h"
#include <ATen/ATen.h>
#include <Python.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <memory>
#include <pybind11/pybind11.h>
#include <limits>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/npu/Module.h>

namespace py = pybind11;

static bool is_mla_dsa_format(kvcache_ops::KVCacheFormat format) {
  return format == kvcache_ops::KVCacheFormat::MLA_KV ||
         format == kvcache_ops::KVCacheFormat::DSA_KV ||
         format == kvcache_ops::KVCacheFormat::MLA_LATENT ||
         format == kvcache_ops::KVCacheFormat::DSA_INDEX;
}

// Map two-group formats to the kernel template they reuse.
// MLA_LATENT has the same 2-plane (k_nope, k_pe) structure as MLA_KV.
// DSA_INDEX is a single plane; mapped to MLA_KV with v_hidden_dims=0
// (V-plane copy becomes a no-op).
static kvcache_ops::KVCacheFormat
kernel_format(kvcache_ops::KVCacheFormat format) {
  if (format == kvcache_ops::KVCacheFormat::DSA_KV)
    return kvcache_ops::KVCacheFormat::DSA_KV;
  // MLA_KV, MLA_LATENT, DSA_INDEX all use the MLA_KV kernel template.
  return kvcache_ops::KVCacheFormat::MLA_KV;
}

static void launch_single_layer_mla_dsa_kernel(const SingleLayerKVConfig &config,
                                               bool page2L) {
  kvcache_ops::single_layer_kv_transfer_kernel_v2_mla_dsa(
      config.ub_params.scalar_type_num, config.ub_params.slot_type_num,
      kernel_format(config.kvcache_format), config.ub_params.aiv_num, config.ub_params.stream,
      config.ptrs.lmc_ptr, config.ptrs.vllm_k_ptr, config.ptrs.vllm_v_ptr,
      config.ptrs.vllm_dsa_ptr, config.ptrs.slot_mapping_ptr,
      config.strides.lmc_bytes, config.strides.vllm_k_bytes,
      config.strides.vllm_v_bytes, config.strides.vllm_dsa_bytes,
      config.ub_params.max_tokens_per_loop, config.k_hidden_dims,
      config.v_hidden_dims, config.dsa_hidden_dims, config.dims.num_tokens,
      config.dims.lmc_num_tokens, config.dims.block_size, page2L,
      config.token_major);
}

/**
 * Quickly offload KV cache from vLLM paged memory to the offloading buffer
 * Processes all the layers at the same time
 *
 * Each layer in vLLM's KV buffer has a shape of
 * [2, PAGE_BUFFER_SIZE, num_heads*head_size]
 *
 * Each AIV Core processes the copy for a token
 *
 * Therefore:
 *  AIV Core - token
 *
 * The function does:
 * slot_id = slot_mapping[tokenId]
 * ptrs[mem_offset(kv, layer, tokenId, hiddenDims)] = key_value[mem_offset(kv,
 * layer, pages, pageSize, slot_id, hiddenDims)]
 *
 * Param:
 *  - direction: false  means LMCache to PagedBuffer, true  means PagedBuffer to
 * LMCache
 */
void multi_layer_kv_transfer(
    torch::Tensor &key_value,            // [kv, num_layer, num_tokens, hidden]
    const torch::Tensor &key_value_ptrs, // [num_layers]
    const torch::Tensor &slot_mapping,   // [num_tokens]
    const torch::Device &paged_memory_device, const int page_buffer_size,
    const bool direction, const bool use_mla, const int kvcache_format_raw,
    const int64_t k_hidden_dims, const int64_t v_hidden_dims,
    const int64_t dsa_hidden_dims) {
  uint8_t *key_value_ptr = get_kernel_ptr<uint8_t, torch::Tensor>(key_value);

  MultiLayerKVConfig config = prepare_multi_layer_kv_config(
      key_value, key_value_ptrs, slot_mapping, paged_memory_device,
      page_buffer_size, direction, use_mla, kvcache_format_raw, k_hidden_dims,
      v_hidden_dims, dsa_hidden_dims);

  // Calculate UB buffer parameters
  compute_multi_layer_ub_params(config, key_value, paged_memory_device,
                                key_value_ptrs);

  at_npu::native::OpCommand cmd;
  cmd.Name("multi_layer_kv_transfer_kernel_v2");
  cmd.SetCustomHandler([config, key_value_ptr]() -> int {
    auto slot_num = vllm_ascend::get_dtype_from_torch(config.slot_type);
    auto dtype_num = vllm_ascend::get_dtype_from_torch(config.scalar_type);

    kvcache_ops::multi_layer_kv_transfer_kernel_v2(
        dtype_num, slot_num, config.kvcache_format, config.aiv_num,
        config.stream, config.page_buffer_ptrs, key_value_ptr,
        config.slot_mapping_ptr, config.hidden_dims, config.kv_size,
        config.num_layers, config.page_buffer_size, config.num_tokens,
        config.singlePerLoopBuffer, config.maxTokensPerLoop, config.direction,
        config.k_hidden_dims, config.v_hidden_dims, config.dsa_hidden_dims);
    return 0;
  });
  cmd.Run();
  return;
};

void fused_multi_layer_kv_transfer(
    torch::Tensor &key_value,            // [kv, num_layer, num_tokens, hidden]
    torch::Tensor &staging_cache,        // staging buffer
    const torch::Tensor &key_value_ptrs, // [num_layers]
    const torch::Tensor &slot_mapping,   // [num_tokens]
    const torch::Device &paged_memory_device, const int page_buffer_size,
    const bool direction, // true: from_gpu, false: to_gpu
    const bool use_mla, const int kvcache_format_raw,
    const int64_t k_hidden_dims, const int64_t v_hidden_dims,
    const int64_t dsa_hidden_dims) {
  // get host cpu buffer pointer for aclrtMemcpyAsync
  uint8_t *key_value_ptr = static_cast<uint8_t *>(key_value.data_ptr());
  uint8_t *staging_cache_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(staging_cache);

  MultiLayerKVConfig config = prepare_multi_layer_kv_config(
      key_value, key_value_ptrs, slot_mapping, paged_memory_device,
      page_buffer_size, direction, use_mla, kvcache_format_raw, k_hidden_dims,
      v_hidden_dims, dsa_hidden_dims);

  compute_multi_layer_ub_params(config, key_value, paged_memory_device,
                                key_value_ptrs);

  // Calculate and verify the CPU buffer size
  // For MLA_KV and DSA_KV, K/V have different hidden_dims
  // Use staging_cache's actual size for verification
  size_t staging_cache_size =
      static_cast<size_t>(staging_cache.numel()) * staging_cache.element_size();

  size_t required_size = 0;
  switch (config.kvcache_format) {
  case kvcache_ops::KVCacheFormat::MLA_KV:
  case kvcache_ops::KVCacheFormat::MLA_LATENT:
    required_size = static_cast<size_t>(config.num_layers) * config.num_tokens *
                    (config.k_hidden_dims + config.v_hidden_dims) *
                    key_value.element_size();
    break;
  case kvcache_ops::KVCacheFormat::DSA_KV:
    required_size =
        static_cast<size_t>(config.num_layers) * config.num_tokens *
        (config.k_hidden_dims + config.v_hidden_dims + config.dsa_hidden_dims) *
        key_value.element_size();
    break;
  case kvcache_ops::KVCacheFormat::DSA_INDEX:
    required_size = static_cast<size_t>(config.num_layers) * config.num_tokens *
                    config.dsa_hidden_dims * key_value.element_size();
    break;
  default:
    required_size = static_cast<size_t>(config.kv_size) * config.num_layers *
                    config.num_tokens * config.hidden_dims *
                    key_value.element_size();
    break;
  }

  TORCH_CHECK(staging_cache_size >= required_size,
              "staging_cache size insufficient: need ", required_size,
              " bytes, got ", staging_cache_size);

  at_npu::native::OpCommand cmd;
  cmd.Name("fused_multi_layer_kv_transfer_kernel_v2");
  cmd.SetCustomHandler([config, staging_cache_ptr, key_value_ptr,
                        required_size]() -> int {
    auto slot_num = vllm_ascend::get_dtype_from_torch(config.slot_type);
    auto dtype_num = vllm_ascend::get_dtype_from_torch(config.scalar_type);

    aclError ret;
    // direction: false = to_gpu (H2D), true = from_gpu (D2H)
    bool isH2D = !config.direction;

    // Step 1: H2D memcpy (to_gpu) currently not used
    if (isH2D) {
      ret = aclrtMemcpyAsync(staging_cache_ptr, required_size, key_value_ptr,
                             required_size, ACL_MEMCPY_HOST_TO_DEVICE,
                             config.stream);
      TORCH_CHECK(ret == ACL_ERROR_NONE,
                  "H2D memcpy failed: cpu_buffer -> staging_cache, ret=", ret);
    }

    // Step 2: Kernel (Gather or Scatter)
    kvcache_ops::multi_layer_kv_transfer_kernel_v2(
        dtype_num, slot_num, config.kvcache_format, config.aiv_num,
        config.stream, config.page_buffer_ptrs, staging_cache_ptr,
        config.slot_mapping_ptr, config.hidden_dims, config.kv_size,
        config.num_layers, config.page_buffer_size, config.num_tokens,
        config.singlePerLoopBuffer, config.maxTokensPerLoop, config.direction,
        config.k_hidden_dims, config.v_hidden_dims, config.dsa_hidden_dims);

    // Step 3: D2H memcpy (from_gpu)
    if (!isH2D) {
      ret = aclrtMemcpyAsync(key_value_ptr, required_size, staging_cache_ptr,
                             required_size, ACL_MEMCPY_DEVICE_TO_HOST,
                             config.stream);
      TORCH_CHECK(ret == ACL_ERROR_NONE,
                  "D2H memcpy failed: staging_cache -> cpu_buffer, ret=", ret);
    }

    return 0;
  });
  cmd.Run();
  return;
}

void multi_layer_kv_transfer_310p(
    torch::Tensor &key_value,            // [kv, num_layer, num_tokens, hidden]
    const torch::Tensor &key_value_ptrs, // [num_layers]
    const torch::Tensor &slot_mapping,   // [num_tokens]
    const torch::Device &paged_memory_device, const int page_buffer_size,
    const bool direction, const bool use_mla, const int num_kv_head,
    const int head_size, const int blockSize, const int kvcache_format_raw) {
  uint8_t *key_value_ptr = get_kernel_ptr<uint8_t, torch::Tensor>(key_value);

  MultiLayerKVConfig config = prepare_multi_layer_kv_config(
      key_value, key_value_ptrs, slot_mapping, paged_memory_device,
      page_buffer_size, direction, use_mla, kvcache_format_raw);

  const c10::OptionalDeviceGuard device_guard(paged_memory_device);
  // we require the kv ptr list to be on the device too
  const c10::OptionalDeviceGuard kv_device_guard(device_of(key_value_ptrs));

  const aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

  at_npu::native::OpCommand cmd;
  cmd.Name("multi_layer_kv_transfer_kernel_310p");
  cmd.SetCustomHandler([config, stream, key_value_ptr, num_kv_head, head_size,
                        blockSize]() -> int {
    auto slot_num = vllm_ascend::get_dtype_from_torch(config.slot_type);
    auto dtype_num = vllm_ascend::get_dtype_from_torch(config.scalar_type);
    auto ascendcPlatform =
        platform_ascendc::PlatformAscendCManager::GetInstance(config.socName);
    uint32_t aiv_num = ascendcPlatform->GetCoreNumAiv();
    kvcache_ops::multi_layer_kv_transfer_kernel_310p(
        dtype_num, slot_num, config.kvcache_format, aiv_num, stream,
        config.page_buffer_ptrs, key_value_ptr, config.slot_mapping_ptr,
        config.hidden_dims, config.kv_size, config.num_layers,
        config.page_buffer_size, config.num_tokens, config.direction,
        num_kv_head, head_size, blockSize);
    return 0;
  });
  cmd.Run();
  return;
};

void multi_layer_kv_transfer_unilateral(
    torch::Tensor &key_value, const torch::Tensor &key_ptrs,
    const torch::Tensor &value_ptrs, const torch::Tensor &slot_mapping,
    const torch::Device &paged_memory_device, const int page_buffer_size,
    const bool direction) {
  // TODO:
  PyErr_SetString(PyExc_NotImplementedError, "Please contact LMCache Ascend.");
  throw py::error_already_set();
};

void single_layer_kv_transfer(
    torch::Tensor
        &lmc_key_value_cache, // [num_tokens, 2, num_heads*head_size]
                              // or [2, num_tokens, num_heads*head_size]
    std::vector<torch::Tensor> &vllm_kv_caches,
    // SEPARATE_KV: list[k_tensor, v_tensor]
    // k_tensor/v_tensor = [num_blocks, block_size, num_heads, head_size]
    // MERGED_KV:
    // vllm_two_major=true:  [2, num_blocks, block_size, num_heads, head_size]
    // vllm_two_major=false: [num_blocks, 2, block_size, num_heads, head_size]
    torch::Tensor &slot_mapping, // [num_tokens]
    const bool direction, // false: LMCache -> Paged, true: Paged -> LMCache
    const int kvcache_format_raw, // 1: MERGED_KV, 2: SEPARATE_KV
    const bool
        token_major, // true: [tokens, 2, hidden], false: [2, tokens, hidden]
    const bool vllm_two_major, // true: [2, blocks, ...], false: [blocks, 2, ...]
                               // (only for MERGED_KV)
    const int64_t k_hidden_dims, const int64_t v_hidden_dims,
    const int64_t dsa_hidden_dims) {
  bool is_separate = validate_vllm_caches(vllm_kv_caches, kvcache_format_raw);

  const c10::OptionalDeviceGuard slot_device_guard(device_of(slot_mapping));

  SingleLayerKVConfig config = prepare_single_layer_kv_config(
      lmc_key_value_cache, vllm_kv_caches, slot_mapping, direction, token_major,
      vllm_two_major, kvcache_format_raw, k_hidden_dims, v_hidden_dims,
      dsa_hidden_dims);

  at_npu::native::OpCommand cmd;

  if (is_mla_dsa_format(config.kvcache_format)) {
    cmd.Name("single_layer_kv_transfer_kernel_v2_mla_dsa");
    cmd.SetCustomHandler([config]() -> int {
      launch_single_layer_mla_dsa_kernel(config, config.direction);
      return 0;
    });
  } else if (!is_separate) {
    cmd.Name("single_layer_kv_transfer_kernel_v2");
    cmd.SetCustomHandler([config]() -> int {
      kvcache_ops::single_layer_kv_transfer_kernel_v2(
          config.ub_params.scalar_type_num, config.ub_params.slot_type_num,
          config.ub_params.aiv_num, config.ub_params.stream,
          config.ptrs.lmc_ptr, config.ptrs.vllm_k_ptr,
          config.ptrs.slot_mapping_ptr, config.strides.vllm_k_stride,
          config.strides.vllm_val_offset, config.strides.vllm_k_bytes,
          config.strides.lmc_token_stride, config.strides.lmc_val_offset,
          config.strides.lmc_bytes, config.ub_params.max_tokens_per_loop,
          config.dims.num_heads, config.dims.head_dims, config.dims.num_tokens,
          config.dims.block_size, config.direction, config.token_major);
      return 0;
    });
  } else {
    cmd.Name("single_layer_kv_transfer_kernel_v2_separate");
    cmd.SetCustomHandler([config]() -> int {
      kvcache_ops::single_layer_kv_transfer_kernel_v2_separate(
          config.ub_params.scalar_type_num, config.ub_params.slot_type_num,
          config.ub_params.aiv_num, config.ub_params.stream,
          config.ptrs.lmc_ptr, config.ptrs.vllm_k_ptr, config.ptrs.vllm_v_ptr,
          config.ptrs.slot_mapping_ptr, config.strides.vllm_k_stride,
          config.strides.vllm_v_stride, config.strides.vllm_k_bytes,
          config.strides.vllm_v_bytes, config.strides.lmc_token_stride,
          config.strides.lmc_val_offset, config.strides.lmc_bytes,
          config.ub_params.max_tokens_per_loop, config.dims.num_heads,
          config.dims.head_dims, config.dims.num_tokens, config.dims.block_size,
          config.direction, config.token_major);
      return 0;
    });
  }
  cmd.Run();
}

void batched_fused_single_layer_kv_transfer(
    std::vector<torch::Tensor>
        &lmc_tensors, // N CPU pinned memory tensors
                      // token_major=true:  [num_tokens, 2, num_heads*head_size]
                      // token_major=false: [2, num_tokens, num_heads*head_size]
    torch::Tensor &staging_cache, // NPU staging buffer
                                  // token_major=true:  [num_tokens, 2,
                                  // num_heads*head_size] token_major=false: [2,
                                  // num_tokens, num_heads*head_size]
    std::vector<torch::Tensor>    // separate format: list[k_tensor, v_tensor]
        &vllm_kv_caches, // k_tensor/v_tensor = [num_blocks, block_size,
                         // num_heads, head_size]
                         //  Merged format:
                         //  vllm_two_major=true:  [2, num_blocks, block_size,
                         //  num_heads, head_size] vllm_two_major=false:
                         //  [num_blocks, 2, block_size, num_heads, head_size]
    torch::Tensor &slot_mapping_full, // [num_tokens]
    std::vector<int64_t>
        &chunk_offsets,                // token offset in staging for each chunk
    std::vector<int64_t> &chunk_sizes, // token count for each chunk
    const bool direction, // false: CPU -> staging -> paged (to_gpu) true: paged
                          // -> staging -> CPU (from_gpu)
    const int kvcache_format_raw,
    const bool
        token_major, // true: [tokens, 2, hidden], false: [2, tokens, hidden]
    const bool vllm_two_major, // true: [2, blocks, ...], false: [blocks, 2, ...]
    const int64_t k_hidden_dims, const int64_t v_hidden_dims,
    const int64_t dsa_hidden_dims) {

  bool is_separate = validate_vllm_caches(vllm_kv_caches, kvcache_format_raw);

  const c10::OptionalDeviceGuard slot_device_guard(
      device_of(slot_mapping_full));

  SingleLayerKVConfig config = prepare_single_layer_kv_config(
      staging_cache, vllm_kv_caches, slot_mapping_full, direction, token_major,
      vllm_two_major, kvcache_format_raw, k_hidden_dims, v_hidden_dims,
      dsa_hidden_dims);

  int64_t element_size = staging_cache.element_size();

  if (is_mla_dsa_format(config.kvcache_format)) {
    auto launcher = [config](bool is_gather) {
      launch_single_layer_mla_dsa_kernel(config, is_gather);
    };
    run_batched_fused_transfer(config, lmc_tensors, chunk_offsets, chunk_sizes,
                               element_size, launcher);
  } else if (!is_separate) {
    auto launcher = [config](bool is_gather) {
      kvcache_ops::single_layer_kv_transfer_kernel_v2(
          config.ub_params.scalar_type_num, config.ub_params.slot_type_num,
          config.ub_params.aiv_num, config.ub_params.stream,
          config.ptrs.lmc_ptr, config.ptrs.vllm_k_ptr,
          config.ptrs.slot_mapping_ptr, config.strides.vllm_k_stride,
          config.strides.vllm_val_offset, config.strides.vllm_k_bytes,
          config.strides.lmc_token_stride, config.strides.lmc_val_offset,
          config.strides.lmc_bytes, config.ub_params.max_tokens_per_loop,
          config.dims.num_heads, config.dims.head_dims, config.dims.num_tokens,
          config.dims.block_size, is_gather, config.token_major);
    };
    run_batched_fused_transfer(config, lmc_tensors, chunk_offsets, chunk_sizes,
                               element_size, launcher);

  } else {
    auto launcher = [config](bool is_gather) {
      kvcache_ops::single_layer_kv_transfer_kernel_v2_separate(
          config.ub_params.scalar_type_num, config.ub_params.slot_type_num,
          config.ub_params.aiv_num, config.ub_params.stream,
          config.ptrs.lmc_ptr, config.ptrs.vllm_k_ptr, config.ptrs.vllm_v_ptr,
          config.ptrs.slot_mapping_ptr, config.strides.vllm_k_stride,
          config.strides.vllm_v_stride, config.strides.vllm_k_bytes,
          config.strides.vllm_v_bytes, config.strides.lmc_token_stride,
          config.strides.lmc_val_offset, config.strides.lmc_bytes,
          config.ub_params.max_tokens_per_loop, config.dims.num_heads,
          config.dims.head_dims, config.dims.num_tokens, config.dims.block_size,
          is_gather, config.token_major);
    };
    run_batched_fused_transfer(config, lmc_tensors, chunk_offsets, chunk_sizes,
                               element_size, launcher);
  }
}

static void launch_sparse_single_layer_kernel(const SingleLayerKVConfig &config,
                                              uint8_t *selected_token_idx_ptr) {
  if (is_mla_dsa_format(config.kvcache_format)) {
    kvcache_ops::single_layer_kv_transfer_kernel_v2_mla_dsa_sparse(
        config.ub_params.scalar_type_num, config.ub_params.slot_type_num,
        kernel_format(config.kvcache_format), config.ub_params.aiv_num, config.ub_params.stream,
        config.ptrs.lmc_ptr, config.ptrs.vllm_k_ptr, config.ptrs.vllm_v_ptr,
        config.ptrs.vllm_dsa_ptr, config.ptrs.slot_mapping_ptr,
        selected_token_idx_ptr, config.strides.lmc_bytes,
        config.strides.vllm_k_bytes, config.strides.vllm_v_bytes,
        config.strides.vllm_dsa_bytes, config.ub_params.max_tokens_per_loop,
        config.k_hidden_dims, config.v_hidden_dims, config.dsa_hidden_dims,
        config.dims.num_tokens, config.dims.lmc_num_tokens,
        config.dims.block_size, config.token_major);
    return;
  }

  bool is_separate =
      config.kvcache_format != kvcache_ops::KVCacheFormat::MERGED_KV;
  if (!is_separate) {
    kvcache_ops::single_layer_kv_transfer_kernel_v2_sparse(
        config.ub_params.scalar_type_num, config.ub_params.slot_type_num,
        config.ub_params.aiv_num, config.ub_params.stream, config.ptrs.lmc_ptr,
        config.ptrs.vllm_k_ptr, config.ptrs.slot_mapping_ptr,
        selected_token_idx_ptr, config.strides.vllm_k_stride,
        config.strides.vllm_val_offset, config.strides.vllm_k_bytes,
        config.strides.lmc_token_stride, config.strides.lmc_val_offset,
        config.strides.lmc_bytes, config.ub_params.max_tokens_per_loop,
        config.dims.num_heads, config.dims.head_dims, config.dims.num_tokens,
        config.dims.block_size, config.token_major);
  } else {
    kvcache_ops::single_layer_kv_transfer_kernel_v2_separate_sparse(
        config.ub_params.scalar_type_num, config.ub_params.slot_type_num,
        config.ub_params.aiv_num, config.ub_params.stream, config.ptrs.lmc_ptr,
        config.ptrs.vllm_k_ptr, config.ptrs.vllm_v_ptr,
        config.ptrs.slot_mapping_ptr, selected_token_idx_ptr,
        config.strides.vllm_k_stride, config.strides.vllm_v_stride,
        config.strides.vllm_k_bytes, config.strides.vllm_v_bytes,
        config.strides.lmc_token_stride, config.strides.lmc_val_offset,
        config.strides.lmc_bytes, config.ub_params.max_tokens_per_loop,
        config.dims.num_heads, config.dims.head_dims, config.dims.num_tokens,
        config.dims.block_size, config.token_major);
  }
}

void sparse_single_layer_kv_transfer(
    torch::Tensor &lmc_key_value_cache, std::vector<torch::Tensor> &vllm_kv_caches,
    torch::Tensor &slot_mapping_packed, torch::Tensor &selected_token_idx,
    const int kvcache_format_raw, const bool token_major,
    const bool vllm_two_major, const int64_t k_hidden_dims,
    const int64_t v_hidden_dims, const int64_t dsa_hidden_dims) {
  validate_vllm_caches(vllm_kv_caches, kvcache_format_raw);
  validate_sparse_single_layer_inputs(slot_mapping_packed, selected_token_idx);

  const c10::OptionalDeviceGuard slot_device_guard(device_of(slot_mapping_packed));

  SingleLayerKVConfig config = prepare_single_layer_kv_config(
      lmc_key_value_cache, vllm_kv_caches, slot_mapping_packed, false,
      token_major, vllm_two_major, kvcache_format_raw, k_hidden_dims,
      v_hidden_dims, dsa_hidden_dims);

  uint8_t *selected_token_idx_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(selected_token_idx);

  at_npu::native::OpCommand cmd;
  if (is_mla_dsa_format(config.kvcache_format)) {
    cmd.Name("single_layer_kv_transfer_kernel_v2_mla_dsa_sparse");
  } else {
    bool is_separate =
        config.kvcache_format != kvcache_ops::KVCacheFormat::MERGED_KV;
    cmd.Name(is_separate ? "single_layer_kv_transfer_kernel_v2_separate_sparse"
                         : "single_layer_kv_transfer_kernel_v2_sparse");
  }

  cmd.SetCustomHandler([config, selected_token_idx_ptr]() -> int {
    launch_sparse_single_layer_kernel(config, selected_token_idx_ptr);
    return 0;
  });
  cmd.Run();
}

namespace {

static void launch_sparse_multi_chunk_direct_kernel(
    const SingleLayerKVConfig &config, uint8_t *selected_token_idx_ptr,
    uint8_t *chunk_ptrs_ptr, int32_t num_chunks, int32_t chunk_size,
    int32_t total_tokens, bool lmc_host_interleaved,
    uint8_t *selected_token_counts_ptr = nullptr, int32_t row_width = 0,
    int32_t request_count = 0, int32_t selected_count_stride = 1) {
  if (is_mla_dsa_format(config.kvcache_format)) {
    kvcache_ops::single_layer_kv_transfer_kernel_v2_mla_dsa_sparse_multi_chunk(
        config.ub_params.scalar_type_num, config.ub_params.slot_type_num,
        kernel_format(config.kvcache_format), config.ub_params.aiv_num, config.ub_params.stream,
        chunk_ptrs_ptr, config.ptrs.vllm_k_ptr, config.ptrs.vllm_v_ptr,
        config.ptrs.vllm_dsa_ptr, config.ptrs.slot_mapping_ptr,
        selected_token_idx_ptr, selected_token_counts_ptr,
        config.strides.vllm_k_bytes,
        config.strides.vllm_v_bytes, config.strides.vllm_dsa_bytes,
        config.ub_params.max_tokens_per_loop, config.k_hidden_dims,
        config.v_hidden_dims, config.dsa_hidden_dims, config.dims.num_tokens,
        num_chunks, chunk_size, total_tokens, config.dims.block_size,
        lmc_host_interleaved, row_width, request_count,
        selected_count_stride);
    return;
  }

  const bool is_separate =
      config.kvcache_format != kvcache_ops::KVCacheFormat::MERGED_KV;
  if (!is_separate) {
    kvcache_ops::single_layer_kv_transfer_kernel_v2_sparse_multi_chunk(
        config.ub_params.scalar_type_num, config.ub_params.slot_type_num,
        config.ub_params.aiv_num, config.ub_params.stream, chunk_ptrs_ptr,
        config.ptrs.vllm_k_ptr, config.ptrs.slot_mapping_ptr,
        selected_token_idx_ptr, config.strides.vllm_k_stride,
        config.strides.vllm_val_offset, config.strides.vllm_k_bytes,
        config.strides.lmc_token_stride, config.strides.lmc_val_offset,
        config.ub_params.max_tokens_per_loop, config.dims.num_heads,
        config.dims.head_dims, config.dims.num_tokens, num_chunks, chunk_size,
        total_tokens, config.dims.block_size, config.token_major);
  } else {
    kvcache_ops::single_layer_kv_transfer_kernel_v2_separate_sparse_multi_chunk(
        config.ub_params.scalar_type_num, config.ub_params.slot_type_num,
        config.ub_params.aiv_num, config.ub_params.stream, chunk_ptrs_ptr,
        config.ptrs.vllm_k_ptr, config.ptrs.vllm_v_ptr,
        config.ptrs.slot_mapping_ptr, selected_token_idx_ptr,
        config.strides.vllm_k_stride, config.strides.vllm_v_stride,
        config.strides.vllm_k_bytes, config.strides.vllm_v_bytes,
        config.strides.lmc_token_stride, config.strides.lmc_val_offset,
        config.ub_params.max_tokens_per_loop, config.dims.num_heads,
        config.dims.head_dims, config.dims.num_tokens, num_chunks, chunk_size,
        total_tokens, config.dims.block_size, config.token_major);
  }
}

static void launch_dense_multi_chunk_direct_kernel(
    const SingleLayerKVConfig &config, uint8_t *chunk_ptrs_ptr,
    uint8_t *chunk_offsets_ptr, uint8_t *chunk_sizes_ptr, int32_t num_chunks,
    int32_t fixed_chunk_size, int32_t total_tokens, bool lmc_host_interleaved,
    bool page2l) {
  TORCH_CHECK(is_mla_dsa_format(config.kvcache_format),
              "Dense direct multi-chunk transfer only supports MLA/DSA formats.");

  kvcache_ops::single_layer_kv_transfer_kernel_v2_mla_dsa_dense_multi_chunk(
      config.ub_params.scalar_type_num, config.ub_params.slot_type_num,
      kernel_format(config.kvcache_format), config.ub_params.aiv_num,
      config.ub_params.stream, chunk_ptrs_ptr, chunk_offsets_ptr,
      chunk_sizes_ptr, config.ptrs.vllm_k_ptr, config.ptrs.vllm_v_ptr,
      config.ptrs.vllm_dsa_ptr, config.ptrs.slot_mapping_ptr,
      config.strides.vllm_k_bytes, config.strides.vllm_v_bytes,
      config.strides.vllm_dsa_bytes, config.ub_params.max_tokens_per_loop,
      config.k_hidden_dims, config.v_hidden_dims, config.dsa_hidden_dims,
      config.dims.num_tokens, num_chunks, fixed_chunk_size, total_tokens,
      config.dims.block_size, page2l, lmc_host_interleaved);
}

static uint32_t direct_aiv_num(int32_t num_tokens) {
  const uint32_t token_cores =
      num_tokens > 0 ? static_cast<uint32_t>(num_tokens) : 1U;
  // The device core count is invariant for the lifetime of a worker process.
  static const uint32_t hardware_cores = [] {
    auto platform =
        platform_ascendc::PlatformAscendCManager::GetInstance(aclrtGetSocName());
    const uint32_t aiv_num = platform->GetCoreNumAiv();
    return std::max(1U, aiv_num);
  }();
  return std::min(hardware_cores, token_cores);
}

} // namespace

void sparse_mla_dsa_batched_direct_kv_transfer(
    std::vector<torch::Tensor> &lmc_tensors,
    std::vector<torch::Tensor> &vllm_kv_caches,
    torch::Tensor &slot_mapping_packed, torch::Tensor &selected_token_idx,
    const int64_t chunk_size, const int64_t total_tokens,
    const int kvcache_format_raw, const bool token_major,
    const bool vllm_two_major, const int64_t k_hidden_dims,
    const int64_t v_hidden_dims, const int64_t dsa_hidden_dims,
    const bool lmc_host_interleaved,
    const c10::optional<torch::Tensor> &chunk_ptrs_npu,
    const c10::optional<torch::Tensor> &selected_token_counts) {
  validate_vllm_caches(vllm_kv_caches, kvcache_format_raw);
  validate_sparse_single_layer_inputs(slot_mapping_packed, selected_token_idx);
  TORCH_CHECK(chunk_size > 0, "chunk_size must be positive.");
  TORCH_CHECK(total_tokens > 0, "total_tokens must be positive.");
  TORCH_CHECK(!lmc_tensors.empty(), "lmc_tensors must not be empty.");

  for (const auto &chunk : lmc_tensors) {
    TORCH_CHECK(
        chunk.device().is_cpu(),
        "Direct sparse retrieve requires CPU pinned memory objects.");
  }

  const c10::OptionalDeviceGuard slot_device_guard(device_of(slot_mapping_packed));

  const int32_t num_sparse =
      static_cast<int32_t>(selected_token_idx.numel());
  if (num_sparse == 0) {
    return;
  }

  const int32_t num_chunks = static_cast<int32_t>(lmc_tensors.size());
  torch::Tensor chunk_ptrs_tensor;
  if (chunk_ptrs_npu.has_value() && chunk_ptrs_npu->defined() &&
      chunk_ptrs_npu->numel() == num_chunks) {
    chunk_ptrs_tensor = *chunk_ptrs_npu;
  } else {
    std::vector<int64_t> chunk_ptrs_host(num_chunks);
    for (int32_t chunk_i = 0; chunk_i < num_chunks; ++chunk_i) {
      chunk_ptrs_host[chunk_i] = reinterpret_cast<int64_t>(
          get_kernel_ptr<uint8_t, torch::Tensor>(lmc_tensors[chunk_i]));
    }
    auto npu_options = slot_mapping_packed.options();
    chunk_ptrs_tensor =
        torch::tensor(chunk_ptrs_host, npu_options.dtype(at::ScalarType::Long));
  }

  SingleLayerKVConfig config = prepare_single_layer_kv_config(
      lmc_tensors[0], vllm_kv_caches, slot_mapping_packed, false, token_major,
      vllm_two_major, kvcache_format_raw, k_hidden_dims, v_hidden_dims,
      dsa_hidden_dims);
  config.dims.num_tokens = num_sparse;
  const int32_t request_count = selected_token_counts.has_value()
      ? static_cast<int32_t>(selected_token_counts->numel())
      : 0;
  const int32_t row_width =
      request_count > 0 ? num_sparse / request_count : 0;
  const int32_t selected_count_stride = selected_token_counts.has_value()
      ? static_cast<int32_t>(selected_token_counts->stride(0))
      : 1;
  // Count-aware payloads retain fixed-width rows so the kernel can skip each
  // row's padded tail.  The connector normally submits one request per
  // launch, therefore request_count is commonly one even when the row
  // contains thousands of selected tokens.  Size the launch from the token
  // capacity and let the kernel shard valid tokens within each row.
  config.ub_params.aiv_num = direct_aiv_num(num_sparse);

  uint8_t *selected_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(selected_token_idx);
  torch::Tensor counts_tensor =
      selected_token_counts.value_or(torch::Tensor());
  uint8_t *counts_ptr = selected_token_counts.has_value()
      ? get_kernel_ptr<uint8_t, torch::Tensor>(counts_tensor)
      : nullptr;
  uint8_t *chunk_ptrs_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(chunk_ptrs_tensor);

  const int32_t chunk_size_i = static_cast<int32_t>(chunk_size);
  const int32_t total_tokens_i = static_cast<int32_t>(total_tokens);

  at_npu::native::OpCommand cmd;
  cmd.Name("sparse_mla_dsa_batched_direct_kv_transfer");
  cmd.SetCustomHandler([config, selected_ptr, counts_ptr, row_width,
                        request_count, selected_count_stride,
                        chunk_ptrs_ptr, num_chunks,
                        chunk_size_i, total_tokens_i,
                        lmc_host_interleaved]() -> int {
    launch_sparse_multi_chunk_direct_kernel(
        config, selected_ptr, chunk_ptrs_ptr, num_chunks, chunk_size_i,
        total_tokens_i, lmc_host_interleaved, counts_ptr, row_width,
        request_count, selected_count_stride);
    return 0;
  });
  cmd.Run();
}

void sparse_mla_dsa_batched_direct_kv_transfer_fast(
    SparseDirectLayerState &layer_state, torch::Tensor &slot_mapping_packed,
    torch::Tensor &selected_token_idx, torch::Tensor &chunk_ptrs_npu,
    const int64_t chunk_size, const int64_t total_tokens,
    const bool lmc_host_interleaved, const bool validate_inputs,
    const c10::optional<torch::Tensor> &selected_token_counts) {
  if (validate_inputs) {
    validate_sparse_single_layer_inputs(slot_mapping_packed, selected_token_idx);
    TORCH_CHECK(chunk_size > 0, "chunk_size must be positive.");
    TORCH_CHECK(total_tokens > 0, "total_tokens must be positive.");
    TORCH_CHECK(chunk_ptrs_npu.defined() && chunk_ptrs_npu.numel() > 0,
                "chunk_ptrs_npu must not be empty.");
    TORCH_CHECK(chunk_ptrs_npu.device().is_privateuseone(),
                "chunk_ptrs_npu must be on NPU.");
  }

  const c10::OptionalDeviceGuard slot_device_guard(device_of(slot_mapping_packed));

  const int32_t num_sparse =
      static_cast<int32_t>(selected_token_idx.numel());
  if (num_sparse == 0) {
    return;
  }

  const int32_t num_chunks = static_cast<int32_t>(chunk_ptrs_npu.numel());

  SingleLayerKVConfig config = layer_state.config;
  config.dims.num_tokens = num_sparse;
  const int32_t request_count = selected_token_counts.has_value()
      ? static_cast<int32_t>(selected_token_counts->numel())
      : 0;
  const int32_t row_width =
      request_count > 0 ? num_sparse / request_count : 0;
  const int32_t selected_count_stride = selected_token_counts.has_value()
      ? static_cast<int32_t>(selected_token_counts->stride(0))
      : 1;
  config.ub_params.aiv_num = direct_aiv_num(num_sparse);
  config.ub_params.stream = c10_npu::getCurrentNPUStream().stream();
  config.ptrs.slot_mapping_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(slot_mapping_packed);

  uint8_t *selected_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(selected_token_idx);
  torch::Tensor counts_tensor =
      selected_token_counts.value_or(torch::Tensor());
  uint8_t *counts_ptr = selected_token_counts.has_value()
      ? get_kernel_ptr<uint8_t, torch::Tensor>(counts_tensor)
      : nullptr;
  uint8_t *chunk_ptrs_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(chunk_ptrs_npu);

  const int32_t chunk_size_i = static_cast<int32_t>(chunk_size);
  const int32_t total_tokens_i = static_cast<int32_t>(total_tokens);

  at_npu::native::OpCommand cmd;
  cmd.Name("sparse_mla_dsa_batched_direct_kv_transfer");
  cmd.SetCustomHandler([config, selected_ptr, counts_ptr, row_width,
                        request_count, selected_count_stride,
                        chunk_ptrs_ptr, num_chunks,
                        chunk_size_i, total_tokens_i,
                        lmc_host_interleaved]() -> int {
    launch_sparse_multi_chunk_direct_kernel(
        config, selected_ptr, chunk_ptrs_ptr, num_chunks, chunk_size_i,
        total_tokens_i, lmc_host_interleaved, counts_ptr, row_width,
        request_count, selected_count_stride);
    return 0;
  });
  cmd.Run();
}

static void *prefetch_gate_address(const torch::Tensor &word) {
#if !LMC_HAS_SFA_STREAM_VALUES
  TORCH_CHECK(false, "Rebuild LMCache-Ascend with CANN stream-value support to use the SFA MoE gate");
#endif
  TORCH_CHECK(word.device().is_privateuseone() && word.scalar_type() == at::kLong &&
                  word.numel() == 1 && word.is_contiguous(),
              "The SFA prefetch gate must be one int64 on the NPU");
  return word.data_ptr<int64_t>();
}

void set_sparse_graph_prefetch_allowed(const torch::Tensor &gate_word, bool allowed) {
  void *address = prefetch_gate_address(gate_word);
  const c10::OptionalDeviceGuard guard(device_of(gate_word));
  aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
  at_npu::native::OpCommand cmd;
  cmd.Name("set_sparse_graph_prefetch_allowed");
  cmd.SetCustomHandler([address, allowed, stream]() -> int {
    return lmc::write_prefetch_gate(address, allowed, stream);
  });
  cmd.Run();
}

SparsePrefetchGate::SparsePrefetchGate(const torch::Tensor &word, int32_t layer)
    : word(word), layer(layer) {
  prefetch_gate_address(word);
  TORCH_CHECK(layer >= 0, "SFA admission layer must be nonnegative");
#if LMC_HAS_SFA_STREAM_VALUES
  if (layer != 0) {
    return;
  }
  const c10::OptionalDeviceGuard guard(device_of(word));
  auto rc = lmc::create_copy_notify(&token);
  TORCH_CHECK(rc == ACL_SUCCESS, "Creating sparse prefetch Notify failed: ", rc);
#endif
}

SparsePrefetchGate::~SparsePrefetchGate() {
#if LMC_HAS_SFA_STREAM_VALUES
  if (token != nullptr) {
    try {
      const c10::OptionalDeviceGuard guard(device_of(word));
      auto rc = lmc::destroy_copy_notify(token);
      if (rc != ACL_SUCCESS) {
        TORCH_WARN("Destroying sparse prefetch Notify failed: ", rc);
      }
    } catch (const std::exception &error) {
      TORCH_WARN("Destroying sparse prefetch Notify failed: ", error.what());
    }
  }
#endif
}

void SparsePrefetchGate::set_open(bool open) const {
  TORCH_CHECK(layer == 0, "Use set_limit for layer-scoped copy admission");
  const c10::OptionalDeviceGuard guard(device_of(word));
  aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
  at_npu::native::OpCommand cmd;
  cmd.Name("set_sparse_graph_copy_window");
  cmd.SetCustomHandler([address = word.data_ptr<int64_t>(), token = token, open, stream]() -> int {
    return lmc::set_copy_window(address, token, open, stream);
  });
  cmd.Run();
}

void SparsePrefetchGate::set_limit(int32_t through_layer) const {
  TORCH_CHECK(layer > 0 && through_layer >= 0, "Invalid layer-scoped SFA admission limit");
  const c10::OptionalDeviceGuard guard(device_of(word));
  aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
  at_npu::native::OpCommand cmd;
  cmd.Name("set_sparse_graph_copy_limit");
  cmd.SetCustomHandler([address = word.data_ptr<int64_t>(), through_layer, stream]() -> int {
    return lmc::write_prefetch_gate(address, through_layer, stream);
  });
  cmd.Run();
}

uint32_t sparse_copy_cores(int64_t capacity, int64_t pieces, bool admitted, int64_t max_cores) {
  TORCH_CHECK(max_cores >= 0 && max_cores <= std::numeric_limits<uint32_t>::max(),
              "max_aiv_cores must be zero (automatic) or a positive uint32 value");
  const int64_t rows = admitted ? 1 + (capacity - 1) / pieces : capacity;
  const uint32_t cores = direct_aiv_num(static_cast<int32_t>(rows));
  return max_cores > 0 ? std::min(cores, static_cast<uint32_t>(max_cores)) : cores;
}

static void check_copy_plan(const torch::Tensor &plan, const c10::Device &device,
                            int64_t requests, int64_t pieces) {
  const int64_t words = requests + lmc::kPieceFields * pieces;
  TORCH_CHECK(words <= std::numeric_limits<int32_t>::max() && plan.dim() == 1 &&
              plan.numel() == words && plan.scalar_type() == at::kInt && plan.is_contiguous() &&
              plan.device() == device && reinterpret_cast<uintptr_t>(plan.data_ptr()) % 64 == 0,
              "copy plan must be an aligned int32 vector sized for the captured requests and pieces");
}

void publish_sparse_copy_plan(const torch::Tensor &counts, torch::Tensor &dense_counts,
                              const torch::Tensor &limits, torch::Tensor &plan,
                              int64_t row_width, int64_t pieces, int64_t max_aiv_cores) {
  TORCH_CHECK(counts.device().is_privateuseone() && counts.dim() == 1 && counts.size(0) > 0 &&
              counts.scalar_type() == at::kInt && counts.stride(0) > 0 &&
              counts.stride(0) <= std::numeric_limits<int32_t>::max(), "invalid producer miss counts");
  const int64_t requests = counts.size(0);
  TORCH_CHECK(row_width > 0 && row_width <= std::numeric_limits<int32_t>::max() / requests &&
              pieces > 1 && pieces <= requests * row_width, "invalid slice plan dimensions");
  TORCH_CHECK(dense_counts.device() == counts.device() && dense_counts.sizes() == counts.sizes() &&
              dense_counts.scalar_type() == at::kInt && dense_counts.is_contiguous() &&
              reinterpret_cast<uintptr_t>(dense_counts.data_ptr()) % 64 == 0, "invalid counts bridge");
  TORCH_CHECK(limits.device() == counts.device() && limits.scalar_type() == at::kInt &&
              limits.is_contiguous() && limits.numel() == requests, "invalid copy plan source limits");
  check_copy_plan(plan, counts.device(), requests, pieces);
  const c10::OptionalDeviceGuard guard(device_of(counts));
  const uint32_t cores = sparse_copy_cores(requests * row_width, pieces, true, max_aiv_cores);
  aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
  auto *source = static_cast<uint8_t *>(counts.data_ptr());
  auto *output = static_cast<uint8_t *>(dense_counts.data_ptr());
  auto *valid = static_cast<uint8_t *>(limits.data_ptr());
  auto *records = static_cast<uint8_t *>(plan.data_ptr());
  const int32_t stride = counts.stride(0);
  at_npu::native::OpCommand cmd;
  cmd.Name("sparse_publish_slice_plan");
  cmd.SetCustomHandler([=]() -> int {
    lmc::launch_sparse_copy_plan(stream, source, output, valid, records, requests, stride, row_width, pieces, cores);
    return 0;
  });
  cmd.Run();
}

void fused_prompt_prewarm(const torch::Tensor &metadata, int64_t layers,
                          int64_t chunks, int64_t chunk_size, int64_t k_bytes,
                          int64_t pe_bytes) {
  TORCH_CHECK(metadata.device().is_privateuseone() && metadata.scalar_type() == at::kLong &&
                  metadata.dim() == 2 && metadata.size(1) == 4 && metadata.is_contiguous(),
              "Prompt prewarm needs a contiguous int64 NPU descriptor matrix");
  constexpr int64_t limit = std::numeric_limits<int32_t>::max();
  TORCH_CHECK(layers > 0 && layers < metadata.size(0) && metadata.size(0) <= limit &&
                  chunks > 0 && chunks <= limit && chunk_size > 0 && chunk_size <= limit,
              "Invalid prompt prewarm geometry");
  TORCH_CHECK(k_bytes > 0 && pe_bytes > 0 && k_bytes % 32 == 0 && pe_bytes % 32 == 0 &&
                  k_bytes <= 16384 && pe_bytes <= 16384, "Invalid prompt prewarm plane widths");
  const int32_t runs = metadata.size(0) - layers;
  const uint32_t cores = direct_aiv_num(std::min(limit, runs * layers));
  const c10::OptionalDeviceGuard guard(device_of(metadata));
  const auto stream = c10_npu::getCurrentNPUStream().stream();
  auto *packed = static_cast<uint8_t *>(metadata.data_ptr());
  at_npu::native::OpCommand cmd;
  cmd.Name("fused_prompt_prewarm");
  cmd.SetCustomHandler([=]() -> int {
    lmc::launch_prompt_prewarm(cores, stream, packed, layers, runs, chunks,
                              chunk_size, k_bytes, pe_bytes);
    return 0;
  });
  cmd.Run();
}

void sparse_graph_kv_transfer(
    const SparseDirectDestinationState &state,
    torch::Tensor &slots, torch::Tensor &selected, torch::Tensor &counts,
    torch::Tensor &ptrs, torch::Tensor &limits, int64_t chunk_size, int64_t max_aiv_cores,
    int64_t pieces, const c10::optional<torch::Tensor> &gate_word,
    const std::shared_ptr<SparsePrefetchGate> &admission, const c10::optional<torch::Tensor> &copy_plan,
    const c10::optional<torch::Tensor> &tp_packet, int64_t tp_rank,
    const c10::optional<torch::Tensor> &tp_ready) {
  // Host metadata checks run at eager warmup/capture only, never on replay.
  TORCH_CHECK(selected.dim() == 2 && selected.is_contiguous(),
              "Graph selected tokens must be a contiguous matrix");
  TORCH_CHECK(slots.sizes() == selected.sizes() && slots.is_contiguous(),
              "Graph slots must match selected tokens");
  TORCH_CHECK(selected.scalar_type() == at::kInt || selected.scalar_type() == at::kLong,
              "Graph selected tokens must be int32/int64");
  TORCH_CHECK(slots.scalar_type() == at::kInt || slots.scalar_type() == at::kLong,
              "Graph slots must be int32/int64");
  const int64_t requests = selected.size(0);
  TORCH_CHECK(requests > 0 && selected.size(1) > 0 &&
                  selected.numel() <= std::numeric_limits<int32_t>::max(),
              "Graph payload exceeds int32 packed addressing");
  TORCH_CHECK(pieces >= 1 && pieces <= selected.numel(),
              "Prefetch pieces must be in [1, packed token capacity]");
  TORCH_CHECK((counts.dim() == 1 || (counts.dim() == 2 && counts.size(1) > 0)) &&
                  counts.size(0) == requests && counts.scalar_type() == at::kInt &&
                  counts.stride(0) > 0 && counts.stride(0) <= std::numeric_limits<int32_t>::max(),
              "Graph counts must have one int32 count per row");
  TORCH_CHECK(limits.numel() == requests && limits.is_contiguous() &&
                  limits.scalar_type() == at::kInt,
              "Graph limits must have one contiguous int32 value per row");
  TORCH_CHECK(ptrs.dim() == 2 && ptrs.size(0) == 2 && ptrs.size(1) > 0 &&
                  ptrs.size(1) % requests == 0 && ptrs.is_contiguous() &&
                  ptrs.scalar_type() == at::kLong,
              "Graph sources must be two contiguous int64 plane tables");
  TORCH_CHECK(chunk_size > 0 && chunk_size <= std::numeric_limits<int32_t>::max() &&
                  ptrs.size(1) <= std::numeric_limits<int32_t>::max() / chunk_size,
              "Graph source capacity exceeds int32 token addressing");
  TORCH_CHECK(state.scalar_type_num == kvcache_ops::AscendType::FP16 ||
                  state.scalar_type_num == kvcache_ops::AscendType::BF16,
              "Graph KV transfer supports FP16/BF16");
  const int64_t k_bytes = state.k_hidden_dims * 2;
  const int64_t pe_bytes = state.v_hidden_dims * 2;
  TORCH_CHECK(state.vllm_k_ptr && state.vllm_v_ptr && k_bytes > 0 && pe_bytes > 0 &&
                  k_bytes % 32 == 0 && pe_bytes % 32 == 0 &&
                  k_bytes <= 16384 && pe_bytes <= 16384,
              "Graph K/PE token widths must be 32-byte aligned and fit copy queues");
  TORCH_CHECK(selected.device().is_privateuseone() && slots.device() == selected.device() &&
                  counts.device() == selected.device() && ptrs.device() == selected.device() &&
                  limits.device() == selected.device(),
              "Graph transfer inputs must be on the same NPU");
  const c10::OptionalDeviceGuard guard(device_of(selected));
  TORCH_CHECK(!gate_word || gate_word->device() == selected.device(),
              "Prefetch gate and transfer must be on the same NPU");
  void *gate = gate_word ? prefetch_gate_address(*gate_word) : nullptr;
  aclrtNotify token = nullptr;
  uint64_t layer = 1;
  if (admission) {
    TORCH_CHECK(!gate_word && admission->word.device() == selected.device(),
                "A copy window requires its own gate on the transfer device");
    gate = admission->word.data_ptr<int64_t>();
    token = admission->token;
    if (admission->layer > 0) {
      layer = static_cast<uint64_t>(admission->layer);
    }
  }
  uint8_t *plan_ptr = nullptr;
  if (copy_plan) {
    TORCH_CHECK(admission && pieces > 1, "shared copy plan requires admitted pieces");
    check_copy_plan(*copy_plan, selected.device(), requests, pieces);
    plan_ptr = static_cast<uint8_t *>(copy_plan->data_ptr());
  }
  uint8_t *packet = nullptr;
  void *ready = nullptr;
  const int32_t row_width = selected.size(1);
  const int64_t shard_rows = ((requests + pieces - 1) / pieces) * row_width;
  if (tp_packet) {
#if LMC_HAS_SFA_TP_HCCL
    TORCH_CHECK(tp_ready && tp_ready->device() == selected.device() &&
                tp_ready->scalar_type() == at::kLong && tp_ready->is_contiguous() && tp_ready->numel() >= 8,
                "missing TP transfer signal");
    ready = tp_ready->data_ptr();
    TORCH_CHECK(requests <= lmc::kTpMaxRequests && pieces <= lmc::kTpMaxRanks &&
                row_width <= 32768 && !admission && !gate_word && !copy_plan && selected.scalar_type() == at::kInt &&
                tp_rank >= 0 && tp_rank < pieces && pieces > 1 &&
                tp_packet->device() == selected.device() && tp_packet->scalar_type() == at::kByte &&
                tp_packet->is_contiguous() && tp_packet->numel() >= shard_rows * (k_bytes + pe_bytes),
                "invalid indexer TP packet");
    packet = tp_packet->data_ptr<uint8_t>();
#else
    TORCH_CHECK(false, "rebuild with HCCL for TP transfers");
#endif
  } else {
    TORCH_CHECK(tp_rank == -1, "TP transfer needs a packet");
  }
  const uint32_t cores = sparse_copy_cores(selected.numel(), pieces, admission != nullptr || packet, max_aiv_cores);
  aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
  auto *slot_ptr = static_cast<uint8_t *>(slots.data_ptr());
  auto *selected_ptr = static_cast<uint8_t *>(selected.data_ptr());
  auto *counts_ptr = static_cast<uint8_t *>(counts.data_ptr());
  auto *ptr_table = static_cast<uint8_t *>(ptrs.data_ptr());
  auto *limit_ptr = static_cast<uint8_t *>(limits.data_ptr());
  const bool index64 = selected.scalar_type() == at::kLong;
  const bool slot64 = slots.scalar_type() == at::kLong;
  const int32_t chunks_per_request = ptrs.size(1) / requests;
  const int32_t count_stride = counts.stride(0);
  const int64_t destination_slots = std::min(state.vllm_k_bytes / k_bytes,
                                            state.vllm_v_bytes / pe_bytes);
  at_npu::native::OpCommand cmd;
  cmd.Name("sparse_graph_kv_transfer");
  cmd.SetCustomHandler([=]() -> int {
#if LMC_HAS_SFA_TP_HCCL
    if (packet) {
      lmc::launch_sparse_graph_piece(
          cores, stream, false, false, packet, packet, slot_ptr, selected_ptr, counts_ptr, ptr_table, limit_ptr,
          static_cast<int32_t>(chunk_size), chunks_per_request, static_cast<int32_t>(requests), row_width,
          count_stride, static_cast<int32_t>(k_bytes), static_cast<int32_t>(pe_bytes), shard_rows,
          static_cast<int32_t>(tp_rank), static_cast<int32_t>(pieces), nullptr, true);
      // The torch_npu ACL headers here may omit stream-value APIs. Use
      // the toolkit-compiled wrapper on the same stream as sfa_copy_tp.
      return lmc::write_prefetch_gate(ready, 1, stream);
    }
#endif
    return lmc::submit_sparse_graph_pieces(stream, gate, static_cast<int32_t>(pieces), [&](int32_t piece) {
      lmc::launch_sparse_graph_piece(
          cores, stream, index64, slot64, state.vllm_k_ptr, state.vllm_v_ptr,
          slot_ptr, selected_ptr, counts_ptr, ptr_table, limit_ptr,
          static_cast<int32_t>(chunk_size), chunks_per_request,
          static_cast<int32_t>(requests), row_width, count_stride,
          static_cast<int32_t>(k_bytes), static_cast<int32_t>(pe_bytes), destination_slots,
          piece, static_cast<int32_t>(pieces), plan_ptr);
    }, token, layer);
  });
  cmd.Run();
}

void sparse_mla_dsa_batched_direct_kv_transfer_prepared(
    const SparseDirectDestinationState &destination_state,
    torch::Tensor &slot_mapping_packed, torch::Tensor &selected_token_idx,
    torch::Tensor &chunk_ptrs_npu, const int64_t chunk_size,
    const int64_t total_tokens, const bool lmc_host_interleaved,
    const c10::optional<torch::Tensor> &selected_token_counts,
    const int64_t diagnostic_layer_id) {
  struct HandlerTiming {
    std::atomic<int64_t> entry_wall_ns{0};
    std::atomic<int64_t> exit_wall_ns{0};
    std::atomic<int64_t> entry_cpu_ns{0};
    std::atomic<int64_t> exit_cpu_ns{0};
  };
  const bool diagnose = lmc::slow_diag::detailed_enabled();
  const int64_t entry_wall_ns = diagnose ? lmc::slow_diag::wall_ns() : 0;
  const int64_t entry_cpu_ns = diagnose ? lmc::slow_diag::thread_cpu_ns() : 0;
  const int gil_held = diagnose ? PyGILState_Check() : 0;
  const c10::OptionalDeviceGuard slot_device_guard(
      device_of(slot_mapping_packed));
  const int64_t guard_wall_ns = diagnose ? lmc::slow_diag::wall_ns() : 0;

  const int32_t num_sparse = static_cast<int32_t>(selected_token_idx.numel());
  if (num_sparse == 0) {
    return;
  }

  const int32_t num_chunks = static_cast<int32_t>(chunk_ptrs_npu.numel());
  const int32_t request_count = selected_token_counts.has_value()
      ? static_cast<int32_t>(selected_token_counts->numel())
      : 0;
  const int32_t row_width =
      request_count > 0 ? num_sparse / request_count : 0;
  const int32_t selected_count_stride = selected_token_counts.has_value()
      ? static_cast<int32_t>(selected_token_counts->stride(0))
      : 1;
  const uint32_t aiv_num = direct_aiv_num(num_sparse);
  const int64_t shape_wall_ns = diagnose ? lmc::slow_diag::wall_ns() : 0;
  aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
  const int64_t stream_wall_ns = diagnose ? lmc::slow_diag::wall_ns() : 0;

  uint8_t *slot_mapping_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(slot_mapping_packed);
  uint8_t *selected_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(selected_token_idx);
  torch::Tensor counts_tensor =
      selected_token_counts.value_or(torch::Tensor());
  uint8_t *counts_ptr = selected_token_counts.has_value()
      ? get_kernel_ptr<uint8_t, torch::Tensor>(counts_tensor)
      : nullptr;
  uint8_t *chunk_ptrs_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(chunk_ptrs_npu);

  const int32_t chunk_size_i = static_cast<int32_t>(chunk_size);
  const int32_t total_tokens_i = static_cast<int32_t>(total_tokens);
  const SparseDirectDestinationState state = destination_state;
  const int64_t pointer_wall_ns = diagnose ? lmc::slow_diag::wall_ns() : 0;
  auto handler_timing = diagnose ? std::make_shared<HandlerTiming>() : nullptr;

  at_npu::native::OpCommand cmd;
  cmd.Name("sparse_mla_dsa_batched_direct_kv_transfer");
  cmd.SetCustomHandler([state, stream, aiv_num, slot_mapping_ptr, selected_ptr,
                        counts_ptr, row_width, request_count,
                        selected_count_stride,
                        chunk_ptrs_ptr, num_sparse, num_chunks, chunk_size_i,
                        total_tokens_i, lmc_host_interleaved,
                        handler_timing]() -> int {
    if (handler_timing) {
      handler_timing->entry_wall_ns.store(lmc::slow_diag::wall_ns(),
                                          std::memory_order_relaxed);
      handler_timing->entry_cpu_ns.store(lmc::slow_diag::thread_cpu_ns(),
                                         std::memory_order_relaxed);
    }
    kvcache_ops::single_layer_kv_transfer_kernel_v2_mla_dsa_sparse_multi_chunk(
        state.scalar_type_num, state.slot_type_num,
        kernel_format(state.kvcache_format), aiv_num, stream, chunk_ptrs_ptr,
        state.vllm_k_ptr, state.vllm_v_ptr, state.vllm_dsa_ptr,
        slot_mapping_ptr, selected_ptr, counts_ptr, state.vllm_k_bytes,
        state.vllm_v_bytes,
        state.vllm_dsa_bytes, state.max_tokens_per_loop, state.k_hidden_dims,
        state.v_hidden_dims, state.dsa_hidden_dims, num_sparse, num_chunks,
        chunk_size_i, total_tokens_i, state.block_size, lmc_host_interleaved,
        row_width, request_count, selected_count_stride);
    if (handler_timing) {
      handler_timing->exit_cpu_ns.store(lmc::slow_diag::thread_cpu_ns(),
                                        std::memory_order_relaxed);
      handler_timing->exit_wall_ns.store(lmc::slow_diag::wall_ns(),
                                         std::memory_order_relaxed);
    }
    return 0;
  });
  const int64_t command_wall_ns = diagnose ? lmc::slow_diag::wall_ns() : 0;
  cmd.Run();
  if (diagnose) {
    const int64_t return_wall_ns = lmc::slow_diag::wall_ns();
    const int64_t return_cpu_ns = lmc::slow_diag::thread_cpu_ns();
    const double total_ms =
        lmc::slow_diag::elapsed_ms(entry_wall_ns, return_wall_ns);
    if (total_ms >= lmc::slow_diag::kSlowPathMs) {
      const int64_t handler_entry_ns =
          handler_timing->entry_wall_ns.load(std::memory_order_relaxed);
      const int64_t handler_exit_ns =
          handler_timing->exit_wall_ns.load(std::memory_order_relaxed);
      const int64_t handler_entry_cpu_ns =
          handler_timing->entry_cpu_ns.load(std::memory_order_relaxed);
      const int64_t handler_exit_cpu_ns =
          handler_timing->exit_cpu_ns.load(std::memory_order_relaxed);
      const double run_to_handler_ms = handler_entry_ns
          ? lmc::slow_diag::elapsed_ms(command_wall_ns, handler_entry_ns)
          : -1.0;
      const double handler_ms = handler_exit_ns
          ? lmc::slow_diag::elapsed_ms(handler_entry_ns, handler_exit_ns)
          : -1.0;
      const double handler_to_return_ms = handler_exit_ns
          ? lmc::slow_diag::elapsed_ms(handler_exit_ns, return_wall_ns)
          : -1.0;
      const double handler_cpu_ms =
          handler_exit_cpu_ns && handler_entry_cpu_ns
          ? lmc::slow_diag::elapsed_ms(handler_entry_cpu_ns,
                                      handler_exit_cpu_ns)
          : -1.0;
      std::fprintf(
          stderr,
          "[LMCACHE_COLD_PERF_NATIVE] {\"schema\":1,\"event\":\"sparse_"
          "prepared_native_slow\",\"pid\":%ld,\"tid\":%ld,\"layer_id\":%ld,"
          "\"gil_held\":%d,\"num_sparse\":%d,\"num_chunks\":%d,"
          "\"total_tokens\":%d,\"total_ms\":%.3f,\"thread_cpu_ms\":%.3f,"
          "\"device_guard_ms\":%.3f,\"shape_ms\":%.3f,\"stream_lookup_ms\":%.3f,"
          "\"pointer_extract_ms\":%.3f,\"command_build_ms\":%.3f,"
          "\"run_to_handler_ms\":%.3f,\"handler_ms\":%.3f,"
          "\"handler_thread_cpu_ms\":%.3f,\"handler_to_return_ms\":%.3f}\n",
          static_cast<long>(getpid()), lmc::slow_diag::thread_id(),
          static_cast<long>(diagnostic_layer_id), gil_held, num_sparse,
          num_chunks, total_tokens_i, total_ms,
          lmc::slow_diag::elapsed_ms(entry_cpu_ns, return_cpu_ns),
          lmc::slow_diag::elapsed_ms(entry_wall_ns, guard_wall_ns),
          lmc::slow_diag::elapsed_ms(guard_wall_ns, shape_wall_ns),
          lmc::slow_diag::elapsed_ms(shape_wall_ns, stream_wall_ns),
          lmc::slow_diag::elapsed_ms(stream_wall_ns, pointer_wall_ns),
          lmc::slow_diag::elapsed_ms(pointer_wall_ns, command_wall_ns),
          run_to_handler_ms, handler_ms, handler_cpu_ms,
          handler_to_return_ms);
    }
  }
}

static void validate_dense_direct_inputs(torch::Tensor &slot_mapping_full,
                                         torch::Tensor &chunk_ptrs_npu,
                                         torch::Tensor &chunk_offsets_npu,
                                         torch::Tensor &chunk_sizes_npu,
                                         int64_t total_tokens,
                                         int64_t fixed_chunk_size) {
  TORCH_CHECK(slot_mapping_full.dim() == 1,
              "slot_mapping_full must be 1D.");
  TORCH_CHECK(chunk_ptrs_npu.dim() == 1, "chunk_ptrs_npu must be 1D.");
  TORCH_CHECK(chunk_offsets_npu.dim() == 1, "chunk_offsets_npu must be 1D.");
  TORCH_CHECK(chunk_sizes_npu.dim() == 1, "chunk_sizes_npu must be 1D.");
  TORCH_CHECK(slot_mapping_full.scalar_type() == at::ScalarType::Int ||
                  slot_mapping_full.scalar_type() == at::ScalarType::Long,
              "slot_mapping_full must be torch.int32 or torch.int64.");
  TORCH_CHECK(chunk_offsets_npu.scalar_type() == at::ScalarType::Int,
              "chunk_offsets_npu must be torch.int32.");
  TORCH_CHECK(chunk_sizes_npu.scalar_type() == at::ScalarType::Int,
              "chunk_sizes_npu must be torch.int32.");
  TORCH_CHECK(chunk_ptrs_npu.scalar_type() == at::ScalarType::Long,
              "chunk_ptrs_npu must be torch.int64.");
  if (fixed_chunk_size > 0) {
    TORCH_CHECK(chunk_offsets_npu.numel() > 0 && chunk_sizes_npu.numel() > 0,
                "fixed dense direct metadata tensors must not be empty.");
  } else {
    TORCH_CHECK(chunk_ptrs_npu.numel() == chunk_offsets_npu.numel() &&
                    chunk_ptrs_npu.numel() == chunk_sizes_npu.numel(),
                "chunk pointer, offset and size tensors must have the same length.");
  }
  TORCH_CHECK(chunk_ptrs_npu.numel() > 0, "chunk_ptrs_npu must not be empty.");
  TORCH_CHECK(total_tokens > 0, "total_tokens must be positive.");
  TORCH_CHECK(fixed_chunk_size >= 0,
              "fixed_chunk_size must be non-negative.");
  TORCH_CHECK(slot_mapping_full.size(0) <= total_tokens,
              "slot_mapping_full length cannot exceed total_tokens.");
  TORCH_CHECK(total_tokens <= std::numeric_limits<int32_t>::max(),
              "total_tokens exceeds dense direct int32 kernel limit.");
  TORCH_CHECK(fixed_chunk_size <= std::numeric_limits<int32_t>::max(),
              "fixed_chunk_size exceeds dense direct int32 kernel limit.");
  TORCH_CHECK(slot_mapping_full.size(0) <= std::numeric_limits<int32_t>::max(),
              "slot_mapping_full length exceeds dense direct int32 kernel limit.");
  TORCH_CHECK(chunk_ptrs_npu.numel() <= std::numeric_limits<int32_t>::max(),
              "chunk count exceeds dense direct int32 kernel limit.");
  if (fixed_chunk_size > 0) {
    const int64_t num_chunks = chunk_ptrs_npu.numel();
    TORCH_CHECK((num_chunks - 1) * fixed_chunk_size < total_tokens &&
                    num_chunks * fixed_chunk_size >= total_tokens,
                "fixed_chunk_size does not cover total_tokens.");
  }
  TORCH_CHECK(slot_mapping_full.device().is_privateuseone(),
              "slot_mapping_full must be on NPU.");
  TORCH_CHECK(chunk_ptrs_npu.device().is_privateuseone(),
              "chunk_ptrs_npu must be on NPU.");
  TORCH_CHECK(chunk_offsets_npu.device().is_privateuseone(),
              "chunk_offsets_npu must be on NPU.");
  TORCH_CHECK(chunk_sizes_npu.device().is_privateuseone(),
              "chunk_sizes_npu must be on NPU.");
}

void dense_mla_dsa_batched_direct_kv_transfer(
    std::vector<torch::Tensor> &lmc_tensors,
    std::vector<torch::Tensor> &vllm_kv_caches,
    torch::Tensor &slot_mapping_full, torch::Tensor &chunk_offsets_npu,
    torch::Tensor &chunk_sizes_npu, const int64_t total_tokens,
    const int kvcache_format_raw, const bool token_major,
    const bool vllm_two_major, const int64_t k_hidden_dims,
    const int64_t v_hidden_dims, const int64_t dsa_hidden_dims,
    const bool lmc_host_interleaved, const bool direction,
    const c10::optional<torch::Tensor> &chunk_ptrs_npu,
    const int64_t fixed_chunk_size) {
  validate_vllm_caches(vllm_kv_caches, kvcache_format_raw);
  TORCH_CHECK(is_mla_dsa_format(
                  static_cast<kvcache_ops::KVCacheFormat>(kvcache_format_raw)),
              "Dense direct transfer only supports MLA/DSA formats.");
  TORCH_CHECK(!lmc_tensors.empty(), "lmc_tensors must not be empty.");

  for (const auto &chunk : lmc_tensors) {
    TORCH_CHECK(chunk.device().is_cpu(),
                "Dense direct transfer requires CPU pinned memory objects.");
  }

  const int64_t num_chunks_i64 = static_cast<int64_t>(lmc_tensors.size());
  torch::Tensor chunk_ptrs_tensor;
  if (chunk_ptrs_npu.has_value() && chunk_ptrs_npu->defined() &&
      chunk_ptrs_npu->numel() == num_chunks_i64) {
    chunk_ptrs_tensor = *chunk_ptrs_npu;
  } else {
    std::vector<int64_t> chunk_ptrs_host(num_chunks_i64);
    for (int64_t chunk_i = 0; chunk_i < num_chunks_i64; ++chunk_i) {
      chunk_ptrs_host[chunk_i] = reinterpret_cast<int64_t>(
          get_kernel_ptr<uint8_t, torch::Tensor>(lmc_tensors[chunk_i]));
    }
    auto npu_options = slot_mapping_full.options();
    chunk_ptrs_tensor =
        torch::tensor(chunk_ptrs_host, npu_options.dtype(at::ScalarType::Long));
  }

  validate_dense_direct_inputs(slot_mapping_full, chunk_ptrs_tensor,
                               chunk_offsets_npu, chunk_sizes_npu,
                               total_tokens, fixed_chunk_size);

  const c10::OptionalDeviceGuard slot_device_guard(device_of(slot_mapping_full));

  const int32_t num_tokens = static_cast<int32_t>(slot_mapping_full.size(0));
  if (num_tokens == 0) {
    return;
  }

  SingleLayerKVConfig config = prepare_single_layer_kv_config(
      lmc_tensors[0], vllm_kv_caches, slot_mapping_full, direction,
      token_major, vllm_two_major, kvcache_format_raw, k_hidden_dims,
      v_hidden_dims, dsa_hidden_dims);
  config.dims.num_tokens = num_tokens;
  config.ub_params.aiv_num = direct_aiv_num(num_tokens);

  uint8_t *chunk_ptrs_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(chunk_ptrs_tensor);
  uint8_t *chunk_offsets_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(chunk_offsets_npu);
  uint8_t *chunk_sizes_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(chunk_sizes_npu);
  const int32_t total_tokens_i = static_cast<int32_t>(total_tokens);
  const int32_t fixed_chunk_size_i = static_cast<int32_t>(fixed_chunk_size);
  const int32_t num_chunks = static_cast<int32_t>(num_chunks_i64);

  at_npu::native::OpCommand cmd;
  cmd.Name("dense_mla_dsa_batched_direct_kv_transfer");
  cmd.SetCustomHandler([config, chunk_ptrs_ptr, chunk_offsets_ptr,
                        chunk_sizes_ptr, num_chunks, fixed_chunk_size_i,
                        total_tokens_i, lmc_host_interleaved, direction]() -> int {
    launch_dense_multi_chunk_direct_kernel(
        config, chunk_ptrs_ptr, chunk_offsets_ptr, chunk_sizes_ptr,
        num_chunks, fixed_chunk_size_i, total_tokens_i, lmc_host_interleaved,
        direction);
    return 0;
  });
  cmd.Run();
}

void dense_mla_dsa_batched_direct_kv_transfer_fast(
    SparseDirectLayerState &layer_state, torch::Tensor &slot_mapping_full,
    torch::Tensor &chunk_ptrs_npu, torch::Tensor &chunk_offsets_npu,
    torch::Tensor &chunk_sizes_npu, const int64_t total_tokens,
    const bool lmc_host_interleaved, const bool direction,
    const bool validate_inputs,
    const int64_t fixed_chunk_size) {
  if (validate_inputs) {
    validate_dense_direct_inputs(slot_mapping_full, chunk_ptrs_npu,
                                 chunk_offsets_npu, chunk_sizes_npu,
                                 total_tokens, fixed_chunk_size);
  }

  const c10::OptionalDeviceGuard slot_device_guard(device_of(slot_mapping_full));

  const int32_t num_tokens = static_cast<int32_t>(slot_mapping_full.size(0));
  if (num_tokens == 0) {
    return;
  }

  const int32_t num_chunks = static_cast<int32_t>(chunk_ptrs_npu.numel());

  SingleLayerKVConfig config = layer_state.config;
  config.dims.num_tokens = num_tokens;
  config.ub_params.aiv_num = direct_aiv_num(num_tokens);
  config.ub_params.stream = c10_npu::getCurrentNPUStream().stream();
  config.ptrs.slot_mapping_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(slot_mapping_full);

  uint8_t *chunk_ptrs_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(chunk_ptrs_npu);
  uint8_t *chunk_offsets_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(chunk_offsets_npu);
  uint8_t *chunk_sizes_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(chunk_sizes_npu);
  const int32_t total_tokens_i = static_cast<int32_t>(total_tokens);
  const int32_t fixed_chunk_size_i = static_cast<int32_t>(fixed_chunk_size);

  at_npu::native::OpCommand cmd;
  cmd.Name("dense_mla_dsa_batched_direct_kv_transfer");
  cmd.SetCustomHandler([config, chunk_ptrs_ptr, chunk_offsets_ptr,
                        chunk_sizes_ptr, num_chunks, fixed_chunk_size_i,
                        total_tokens_i, lmc_host_interleaved, direction]() -> int {
    launch_dense_multi_chunk_direct_kernel(
        config, chunk_ptrs_ptr, chunk_offsets_ptr, chunk_sizes_ptr,
        num_chunks, fixed_chunk_size_i, total_tokens_i, lmc_host_interleaved,
        direction);
    return 0;
  });
  cmd.Run();
}

void dense_mla_dsa_batched_direct_kv_transfer_prepared(
    const SparseDirectDestinationState &destination_state,
    torch::Tensor &slot_mapping_full, torch::Tensor &chunk_ptrs_npu,
    torch::Tensor &chunk_offsets_npu, torch::Tensor &chunk_sizes_npu,
    const int64_t total_tokens, const bool lmc_host_interleaved,
    const bool validate_inputs, const int64_t fixed_chunk_size) {
  if (validate_inputs) {
    validate_dense_direct_inputs(slot_mapping_full, chunk_ptrs_npu,
                                 chunk_offsets_npu, chunk_sizes_npu,
                                 total_tokens, fixed_chunk_size);
  }

  const c10::OptionalDeviceGuard slot_device_guard(device_of(slot_mapping_full));
  const int32_t num_tokens = static_cast<int32_t>(slot_mapping_full.size(0));
  if (num_tokens == 0) {
    return;
  }

  const aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
  uint8_t *slot_mapping_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(slot_mapping_full);
  uint8_t *chunk_ptrs_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(chunk_ptrs_npu);
  uint8_t *chunk_offsets_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(chunk_offsets_npu);
  uint8_t *chunk_sizes_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(chunk_sizes_npu);
  const int32_t num_chunks = static_cast<int32_t>(chunk_ptrs_npu.numel());
  const int32_t total_tokens_i = static_cast<int32_t>(total_tokens);
  const int32_t fixed_chunk_size_i = static_cast<int32_t>(fixed_chunk_size);
  const uint32_t aiv_num = direct_aiv_num(num_tokens);
  const SparseDirectDestinationState state = destination_state;

  at_npu::native::OpCommand cmd;
  cmd.Name("dense_mla_dsa_batched_direct_kv_transfer");
  cmd.SetCustomHandler([state, stream, aiv_num, slot_mapping_ptr,
                        chunk_ptrs_ptr, chunk_offsets_ptr, chunk_sizes_ptr,
                        num_tokens, num_chunks, fixed_chunk_size_i,
                        total_tokens_i, lmc_host_interleaved]() -> int {
    kvcache_ops::single_layer_kv_transfer_kernel_v2_mla_dsa_dense_multi_chunk(
        state.scalar_type_num, state.slot_type_num,
        kernel_format(state.kvcache_format), aiv_num, stream, chunk_ptrs_ptr,
        chunk_offsets_ptr, chunk_sizes_ptr, state.vllm_k_ptr, state.vllm_v_ptr,
        state.vllm_dsa_ptr, slot_mapping_ptr, state.vllm_k_bytes,
        state.vllm_v_bytes, state.vllm_dsa_bytes, state.max_tokens_per_loop,
        state.k_hidden_dims, state.v_hidden_dims, state.dsa_hidden_dims,
        num_tokens, num_chunks, fixed_chunk_size_i, total_tokens_i,
        state.block_size, false, lmc_host_interleaved);
    return 0;
  });
  cmd.Run();
}

void dense_mla_dsa_group_direct_kv_transfer_fast(
    const std::vector<SparseDirectLayerState> &layer_states,
    torch::Tensor &slot_mapping_full, torch::Tensor &layer_chunk_ptrs_npu,
    torch::Tensor &chunk_offsets_npu, torch::Tensor &chunk_sizes_npu,
    const int64_t total_tokens, const bool lmc_host_interleaved,
    const bool direction, const bool validate_inputs,
    const int64_t fixed_chunk_size) {
  TORCH_CHECK(!layer_states.empty(), "layer_states must not be empty.");
  TORCH_CHECK(layer_chunk_ptrs_npu.dim() == 2,
              "layer_chunk_ptrs_npu must be 2D [layers, chunks].");
  TORCH_CHECK(layer_chunk_ptrs_npu.size(0) ==
                  static_cast<int64_t>(layer_states.size()),
              "layer pointer table row count must match layer_states.");
  TORCH_CHECK(layer_chunk_ptrs_npu.size(1) > 0,
              "layer pointer table must contain at least one chunk.");
  TORCH_CHECK(layer_chunk_ptrs_npu.is_contiguous(),
              "layer_chunk_ptrs_npu must be contiguous.");

  if (validate_inputs) {
    torch::Tensor first_pointer_row = layer_chunk_ptrs_npu.select(0, 0);
    validate_dense_direct_inputs(slot_mapping_full, first_pointer_row,
                                 chunk_offsets_npu, chunk_sizes_npu,
                                 total_tokens, fixed_chunk_size);
    TORCH_CHECK(layer_states.size() <=
                    static_cast<size_t>(std::numeric_limits<int32_t>::max()),
                "layer count exceeds dense direct int32 kernel limit.");
    TORCH_CHECK(layer_chunk_ptrs_npu.device() == slot_mapping_full.device() &&
                    chunk_offsets_npu.device() == slot_mapping_full.device() &&
                    chunk_sizes_npu.device() == slot_mapping_full.device(),
                "dense group metadata tensors must use the slot-mapping "
                "device index.");
    TORCH_CHECK(chunk_offsets_npu.numel() == chunk_sizes_npu.numel(),
                "chunk offset and size metadata lengths must match.");
  }

  const c10::OptionalDeviceGuard slot_device_guard(device_of(slot_mapping_full));
  const int32_t num_tokens = static_cast<int32_t>(slot_mapping_full.size(0));
  if (num_tokens == 0) {
    return;
  }
  const int32_t num_chunks =
      static_cast<int32_t>(layer_chunk_ptrs_npu.size(1));

  const aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
  uint8_t *slot_mapping_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(slot_mapping_full);
  uint8_t *layer_chunk_ptrs_base =
      get_kernel_ptr<uint8_t, torch::Tensor>(layer_chunk_ptrs_npu);
  uint8_t *chunk_offsets_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(chunk_offsets_npu);
  uint8_t *chunk_sizes_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(chunk_sizes_npu);

  std::vector<SingleLayerKVConfig> configs;
  configs.reserve(layer_states.size());
  for (const auto &layer_state : layer_states) {
    SingleLayerKVConfig config = layer_state.config;
    config.dims.num_tokens = num_tokens;
    config.ub_params.aiv_num = direct_aiv_num(num_tokens);
    config.ub_params.stream = stream;
    config.ptrs.slot_mapping_ptr = slot_mapping_ptr;
    configs.push_back(config);
  }

  const int32_t total_tokens_i = static_cast<int32_t>(total_tokens);
  const int32_t fixed_chunk_size_i = static_cast<int32_t>(fixed_chunk_size);
  const int64_t pointer_row_bytes =
      static_cast<int64_t>(num_chunks) * sizeof(int64_t);
  at_npu::native::OpCommand cmd;
  cmd.Name("dense_mla_dsa_group_direct_kv_transfer");
  cmd.SetCustomHandler(
      [configs, layer_chunk_ptrs_base, chunk_offsets_ptr, chunk_sizes_ptr,
       num_chunks, pointer_row_bytes, fixed_chunk_size_i, total_tokens_i,
       lmc_host_interleaved, direction]() -> int {
        for (size_t layer_id = 0; layer_id < configs.size(); ++layer_id) {
          uint8_t *layer_chunk_ptrs =
              layer_chunk_ptrs_base + layer_id * pointer_row_bytes;
          launch_dense_multi_chunk_direct_kernel(
              configs[layer_id], layer_chunk_ptrs, chunk_offsets_ptr,
              chunk_sizes_ptr, num_chunks, fixed_chunk_size_i, total_tokens_i,
              lmc_host_interleaved, direction);
        }
        return 0;
      });
  cmd.Run();
}

void batched_fused_sparse_single_layer_kv_transfer(
    std::vector<torch::Tensor> &lmc_tensors, torch::Tensor &staging_cache,
    std::vector<torch::Tensor> &vllm_kv_caches,
    torch::Tensor &slot_mapping_packed, torch::Tensor &selected_token_idx,
    std::vector<int64_t> &chunk_offsets, std::vector<int64_t> &chunk_sizes,
    const int kvcache_format_raw, const bool token_major,
    const bool vllm_two_major, const int64_t k_hidden_dims,
    const int64_t v_hidden_dims, const int64_t dsa_hidden_dims,
    const c10::optional<torch::Tensor> &sparse_indices_cpu) {
  validate_vllm_caches(vllm_kv_caches, kvcache_format_raw);
  validate_sparse_single_layer_inputs(slot_mapping_packed, selected_token_idx);

  const c10::OptionalDeviceGuard slot_device_guard(device_of(slot_mapping_packed));

  SingleLayerKVConfig config = prepare_single_layer_kv_config(
      staging_cache, vllm_kv_caches, slot_mapping_packed, false, token_major,
      vllm_two_major, kvcache_format_raw, k_hidden_dims, v_hidden_dims,
      dsa_hidden_dims);

  uint8_t *selected_token_idx_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(selected_token_idx);
  int64_t element_size = staging_cache.element_size();

  auto launcher = [config, selected_token_idx_ptr]() {
    launch_sparse_single_layer_kernel(config, selected_token_idx_ptr);
  };

  run_batched_fused_sparse_transfer(config, lmc_tensors, chunk_offsets,
                                    chunk_sizes, element_size,
                                    selected_token_idx, sparse_indices_cpu,
                                    launcher);
}

void load_and_reshape_flash(
    torch::Tensor &key_value, // [2, num_layer, num_tokens, num_heads*head_size]
                              // must be one gpu / pinned cpu
    torch::Tensor &key_cache, // [num_blocks, block_size, num_heads, head_size]
    torch::Tensor
        &value_cache, // [num_blocks, block_size, num_heads, head_size]
    torch::Tensor &slot_mapping, // [num_tokens],
    const int layer_idx) {

  uint8_t *key_value_ptr = get_kernel_ptr<uint8_t, torch::Tensor>(key_value);
  uint8_t *key_cache_ptr = get_kernel_ptr<uint8_t, torch::Tensor>(key_cache);
  uint8_t *value_cache_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(value_cache);

  uint8_t *slot_mapping_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(slot_mapping);

  int num_tokens = slot_mapping.size(0);
  int num_layers = key_value.size(1);
  int block_size = key_cache.size(1);
  int num_blocks = key_cache.size(0);
  int hidden_dims = key_value.size(-1);
  const c10::OptionalDeviceGuard device_guard(device_of(key_cache));
  const aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

  at::ScalarType scalar_type = key_value.scalar_type();
  at::ScalarType slot_type = slot_mapping.scalar_type();
  const char *socName = aclrtGetSocName();

  at_npu::native::OpCommand cmd;
  cmd.Name("load_and_reshape_flash_kernel");
  cmd.SetCustomHandler([scalar_type, slot_type, socName, stream, key_value_ptr,
                        key_cache_ptr, value_cache_ptr, slot_mapping_ptr,
                        hidden_dims, num_blocks, block_size, num_tokens,
                        num_layers, layer_idx]() -> int {
    auto slot_num = vllm_ascend::get_dtype_from_torch(slot_type);
    auto dtype_num = vllm_ascend::get_dtype_from_torch(scalar_type);
    auto ascendcPlatform =
        platform_ascendc::PlatformAscendCManager::GetInstance(socName);
    uint32_t aiv_num = ascendcPlatform->GetCoreNumAiv();
    kvcache_ops::load_and_reshape_flash_kernel(
        dtype_num, slot_num, aiv_num, stream, key_value_ptr, key_cache_ptr,
        value_cache_ptr, slot_mapping_ptr, hidden_dims, num_blocks, block_size,
        num_tokens, num_layers, layer_idx, true);
    return 0;
  });
  cmd.Run();
  return;
};

void reshape_and_cache_back_flash(
    torch::Tensor &key_value, // [2, num_layer, num_tokens, num_heads*head_size]
                              // must be one gpu / pinned cpu
    torch::Tensor &key_cache, // [num_blocks, block_size, num_heads, head_size]
    torch::Tensor
        &value_cache, // [num_blocks, block_size, num_heads, head_size]
    torch::Tensor &slot_mapping, // [num_tokens],
    const int layer_idx) {

  uint8_t *key_value_ptr = get_kernel_ptr<uint8_t, torch::Tensor>(key_value);
  uint8_t *key_cache_ptr = get_kernel_ptr<uint8_t, torch::Tensor>(key_cache);
  uint8_t *value_cache_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(value_cache);

  uint8_t *slot_mapping_ptr =
      get_kernel_ptr<uint8_t, torch::Tensor>(slot_mapping);

  int num_tokens = slot_mapping.size(0);
  int num_layers = key_value.size(1);
  int block_size = key_cache.size(1);
  int num_blocks = key_cache.size(0);
  int hidden_dims = key_value.size(-1);
  const c10::OptionalDeviceGuard device_guard(device_of(key_cache));
  const aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

  at::ScalarType scalar_type = key_value.scalar_type();
  at::ScalarType slot_type = slot_mapping.scalar_type();

  const char *socName = aclrtGetSocName();

  at_npu::native::OpCommand cmd;
  cmd.Name("reshape_and_cache_back_flash");
  cmd.SetCustomHandler([scalar_type, slot_type, socName, stream, key_value_ptr,
                        key_cache_ptr, value_cache_ptr, slot_mapping_ptr,
                        hidden_dims, num_blocks, block_size, num_tokens,
                        num_layers, layer_idx]() -> int {
    auto slot_num = vllm_ascend::get_dtype_from_torch(slot_type);
    auto dtype_num = vllm_ascend::get_dtype_from_torch(scalar_type);
    auto ascendcPlatform =
        platform_ascendc::PlatformAscendCManager::GetInstance(socName);
    uint32_t aiv_num = ascendcPlatform->GetCoreNumAiv();
    kvcache_ops::load_and_reshape_flash_kernel(
        dtype_num, slot_num, aiv_num, stream, key_value_ptr, key_cache_ptr,
        value_cache_ptr, slot_mapping_ptr, hidden_dims, num_blocks, block_size,
        num_tokens, num_layers, layer_idx, false);
    return 0;
  });
  cmd.Run();
  return;
};
