// SPDX-License-Identifier: Apache-2.0

#include "cachegen_kernels.h"
#include "dcmi_management.h"
#include "managed_mem.h"
#include "mem_alloc.h"
#include "mem_kernels.h"
#include "indexer_c8.h"
#include "graph/host_dma.h"
#if LMC_HAS_SFA_HOST_DMA
#include "graph/host_dma_pack_team.h"
#include "graph/host_dma_pack_trace.h"
#endif
#include "graph/sparse_graph_kernel.h"
#include "pos_kernels.h"
#include <cstdint>
#include <chrono>
#include <iostream>
#include <tuple>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/torch.h>

namespace py = pybind11;

std::vector<torch::Tensor> normalize_kv_caches(const py::object &input) {
  if (THPVariable_Check(input.ptr())) {
    return {input.cast<torch::Tensor>()};
  } else if (py::isinstance<py::tuple>(input)) {
    return input.cast<std::vector<torch::Tensor>>();
  } else {
    throw std::runtime_error(
        "vllm_kv_caches must be a Tensor or a tuple of Tensors");
  }
}

void single_layer_kv_transfer_wrapper(
    torch::Tensor &lmc_key_value_cache, const py::object &vllm_kv_caches_obj,
    torch::Tensor &slot_mapping, bool direction, int kvcache_format_raw,
    bool token_major, bool vllm_two_major, int64_t k_hidden_dims = 0,
    int64_t v_hidden_dims = 0, int64_t dsa_hidden_dims = 0) {
  auto vllm_kv_caches = normalize_kv_caches(vllm_kv_caches_obj);
  single_layer_kv_transfer(lmc_key_value_cache, vllm_kv_caches, slot_mapping,
                           direction, kvcache_format_raw, token_major,
                           vllm_two_major, k_hidden_dims, v_hidden_dims,
                           dsa_hidden_dims);
}

void batched_fused_single_layer_kv_transfer_wrapper(
    std::vector<torch::Tensor> &lmc_tensors, torch::Tensor &staging_cache,
    const py::object &vllm_kv_caches_obj, torch::Tensor &slot_mapping_full,
    std::vector<int64_t> &chunk_offsets, std::vector<int64_t> &chunk_sizes,
    bool direction, int kvcache_format_raw, bool token_major,
    bool vllm_two_major, int64_t k_hidden_dims = 0, int64_t v_hidden_dims = 0,
    int64_t dsa_hidden_dims = 0) {
  auto vllm_kv_caches = normalize_kv_caches(vllm_kv_caches_obj);
  batched_fused_single_layer_kv_transfer(
      lmc_tensors, staging_cache, vllm_kv_caches, slot_mapping_full,
      chunk_offsets, chunk_sizes, direction, kvcache_format_raw, token_major,
      vllm_two_major, k_hidden_dims, v_hidden_dims, dsa_hidden_dims);
}

void sparse_single_layer_kv_transfer_wrapper(
    torch::Tensor &lmc_key_value_cache, const py::object &vllm_kv_caches_obj,
    torch::Tensor &slot_mapping_packed, torch::Tensor &selected_token_idx,
    int kvcache_format_raw, bool token_major, bool vllm_two_major,
    int64_t k_hidden_dims = 0, int64_t v_hidden_dims = 0,
    int64_t dsa_hidden_dims = 0) {
  auto vllm_kv_caches = normalize_kv_caches(vllm_kv_caches_obj);
  sparse_single_layer_kv_transfer(lmc_key_value_cache, vllm_kv_caches,
                                  slot_mapping_packed, selected_token_idx,
                                  kvcache_format_raw, token_major,
                                  vllm_two_major, k_hidden_dims, v_hidden_dims,
                                  dsa_hidden_dims);
}

void batched_fused_sparse_single_layer_kv_transfer_wrapper(
    std::vector<torch::Tensor> &lmc_tensors, torch::Tensor &staging_cache,
    const py::object &vllm_kv_caches_obj, torch::Tensor &slot_mapping_packed,
    torch::Tensor &selected_token_idx, std::vector<int64_t> &chunk_offsets,
    std::vector<int64_t> &chunk_sizes, int kvcache_format_raw, bool token_major,
    bool vllm_two_major, int64_t k_hidden_dims = 0, int64_t v_hidden_dims = 0,
    int64_t dsa_hidden_dims = 0,
    c10::optional<torch::Tensor> sparse_indices_cpu = c10::nullopt) {
  auto vllm_kv_caches = normalize_kv_caches(vllm_kv_caches_obj);
  batched_fused_sparse_single_layer_kv_transfer(
      lmc_tensors, staging_cache, vllm_kv_caches, slot_mapping_packed,
      selected_token_idx, chunk_offsets, chunk_sizes, kvcache_format_raw,
      token_major, vllm_two_major, k_hidden_dims, v_hidden_dims,
      dsa_hidden_dims, sparse_indices_cpu);
}

void sparse_mla_dsa_batched_direct_kv_transfer_wrapper(
    std::vector<torch::Tensor> &lmc_tensors, const py::object &vllm_kv_caches_obj,
    torch::Tensor &slot_mapping_packed, torch::Tensor &selected_token_idx,
    int64_t chunk_size, int64_t total_tokens, int kvcache_format_raw,
    bool token_major, bool vllm_two_major, int64_t k_hidden_dims = 0,
    int64_t v_hidden_dims = 0, int64_t dsa_hidden_dims = 0,
    bool lmc_host_interleaved = false,
    const c10::optional<torch::Tensor> &chunk_ptrs_npu = c10::nullopt,
    const c10::optional<torch::Tensor> &selected_token_counts = c10::nullopt) {
  auto vllm_kv_caches = normalize_kv_caches(vllm_kv_caches_obj);
  sparse_mla_dsa_batched_direct_kv_transfer(
      lmc_tensors, vllm_kv_caches, slot_mapping_packed, selected_token_idx,
      chunk_size, total_tokens, kvcache_format_raw, token_major, vllm_two_major,
      k_hidden_dims, v_hidden_dims, dsa_hidden_dims, lmc_host_interleaved,
      chunk_ptrs_npu, selected_token_counts);
}

SparseDirectLayerState prepare_sparse_direct_layer_state_wrapper(
    torch::Tensor &lmc_layout_sample, const py::object &vllm_kv_caches_obj,
    torch::Tensor &slot_mapping_ref, bool token_major, bool vllm_two_major,
    int kvcache_format_raw, int64_t k_hidden_dims, int64_t v_hidden_dims,
    int64_t dsa_hidden_dims, int32_t lmc_num_tokens) {
  auto vllm_kv_caches = normalize_kv_caches(vllm_kv_caches_obj);
  return prepare_sparse_direct_layer_state(
      lmc_layout_sample, vllm_kv_caches, slot_mapping_ref, token_major,
      vllm_two_major, kvcache_format_raw, k_hidden_dims, v_hidden_dims,
      dsa_hidden_dims, lmc_num_tokens);
}

SparseDirectDestinationState prepare_sparse_direct_destination_state_wrapper(
    const py::object &vllm_kv_caches_obj, const torch::Tensor &slot_mapping_ref,
    int kvcache_format_raw, int64_t k_hidden_dims, int64_t v_hidden_dims,
    int64_t dsa_hidden_dims) {
  auto vllm_kv_caches = normalize_kv_caches(vllm_kv_caches_obj);
  return prepare_sparse_direct_destination_state(
      vllm_kv_caches, slot_mapping_ref.scalar_type(), kvcache_format_raw,
      k_hidden_dims, v_hidden_dims, dsa_hidden_dims);
}

void sparse_mla_dsa_batched_direct_kv_transfer_fast_wrapper(
    SparseDirectLayerState &layer_state, torch::Tensor &slot_mapping_packed,
    torch::Tensor &selected_token_idx, torch::Tensor &chunk_ptrs_npu,
    int64_t chunk_size, int64_t total_tokens, bool lmc_host_interleaved,
    bool validate_inputs,
    const c10::optional<torch::Tensor> &selected_token_counts = c10::nullopt) {
  sparse_mla_dsa_batched_direct_kv_transfer_fast(
      layer_state, slot_mapping_packed, selected_token_idx, chunk_ptrs_npu,
      chunk_size, total_tokens, lmc_host_interleaved, validate_inputs,
      selected_token_counts);
}

void sparse_mla_dsa_batched_direct_kv_transfer_prepared_wrapper(
    const SparseDirectDestinationState &destination_state,
    torch::Tensor &slot_mapping_packed, torch::Tensor &selected_token_idx,
    torch::Tensor &chunk_ptrs_npu, int64_t chunk_size, int64_t total_tokens,
    bool lmc_host_interleaved,
    const c10::optional<torch::Tensor> &selected_token_counts = c10::nullopt,
    int64_t diagnostic_layer_id = -1) {
  sparse_mla_dsa_batched_direct_kv_transfer_prepared(
      destination_state, slot_mapping_packed, selected_token_idx,
      chunk_ptrs_npu, chunk_size, total_tokens, lmc_host_interleaved,
      selected_token_counts, diagnostic_layer_id);
}

void dense_mla_dsa_batched_direct_kv_transfer_wrapper(
    std::vector<torch::Tensor> &lmc_tensors, const py::object &vllm_kv_caches_obj,
    torch::Tensor &slot_mapping_full, torch::Tensor &chunk_offsets_npu,
    torch::Tensor &chunk_sizes_npu, int64_t total_tokens,
    int kvcache_format_raw, bool token_major, bool vllm_two_major,
    int64_t k_hidden_dims = 0, int64_t v_hidden_dims = 0,
    int64_t dsa_hidden_dims = 0, bool lmc_host_interleaved = false,
    bool direction = false,
    const c10::optional<torch::Tensor> &chunk_ptrs_npu = c10::nullopt,
    int64_t fixed_chunk_size = 0) {
  auto vllm_kv_caches = normalize_kv_caches(vllm_kv_caches_obj);
  dense_mla_dsa_batched_direct_kv_transfer(
      lmc_tensors, vllm_kv_caches, slot_mapping_full, chunk_offsets_npu,
      chunk_sizes_npu, total_tokens, kvcache_format_raw, token_major,
      vllm_two_major, k_hidden_dims, v_hidden_dims, dsa_hidden_dims,
      lmc_host_interleaved, direction, chunk_ptrs_npu, fixed_chunk_size);
}

void dense_mla_dsa_batched_direct_kv_transfer_fast_wrapper(
    SparseDirectLayerState &layer_state, torch::Tensor &slot_mapping_full,
    torch::Tensor &chunk_ptrs_npu, torch::Tensor &chunk_offsets_npu,
    torch::Tensor &chunk_sizes_npu, int64_t total_tokens,
    bool lmc_host_interleaved, bool direction, bool validate_inputs,
    int64_t fixed_chunk_size = 0) {
  dense_mla_dsa_batched_direct_kv_transfer_fast(
      layer_state, slot_mapping_full, chunk_ptrs_npu, chunk_offsets_npu,
      chunk_sizes_npu, total_tokens, lmc_host_interleaved, direction,
      validate_inputs, fixed_chunk_size);
}

py::tuple dense_mla_dsa_group_direct_kv_transfer_fast_wrapper(
    const py::sequence &layer_state_objects,
    const py::sequence &layer_tensor_objects, torch::Tensor &slot_mapping_full,
    torch::Tensor &chunk_offsets_npu, torch::Tensor &chunk_sizes_npu,
    int64_t total_tokens, bool lmc_host_interleaved, bool direction,
    bool validate_inputs, int64_t fixed_chunk_size = 0) {
  std::vector<SparseDirectLayerState> layer_states;
  layer_states.reserve(py::len(layer_state_objects));
  for (const py::handle layer_state_object : layer_state_objects) {
    layer_states.push_back(py::cast<SparseDirectLayerState &>(layer_state_object));
  }
  TORCH_CHECK(!layer_states.empty(), "layer_states must not be empty.");
  TORCH_CHECK(static_cast<size_t>(py::len(layer_tensor_objects)) ==
                  layer_states.size(),
              "layer tensor rows must match layer states.");

  std::vector<std::vector<int64_t>> host_pointer_rows;
  std::vector<int64_t> flat_host_pointers;
  host_pointer_rows.reserve(layer_states.size());
  int64_t num_chunks = -1;
  for (size_t layer_id = 0; layer_id < layer_states.size(); ++layer_id) {
    const py::sequence layer_tensors =
        py::reinterpret_borrow<py::sequence>(layer_tensor_objects[layer_id]);
    if (num_chunks < 0) {
      num_chunks = py::len(layer_tensors);
      TORCH_CHECK(num_chunks > 0,
                  "each group store layer must contain at least one chunk.");
      flat_host_pointers.reserve(layer_states.size() * num_chunks);
    }
    TORCH_CHECK(py::len(layer_tensors) == num_chunks,
                "all group store layers must have the same chunk count.");
    std::vector<int64_t> pointer_row;
    pointer_row.reserve(num_chunks);
    for (int64_t chunk_id = 0; chunk_id < num_chunks; ++chunk_id) {
      torch::Tensor tensor = layer_tensors[chunk_id].cast<torch::Tensor>();
      TORCH_CHECK(tensor.device().is_cpu(),
                  "group direct store requires CPU destination tensors.");
      void *device_ptr = get_device_ptr(tensor.data_ptr());
      TORCH_CHECK(device_ptr != nullptr,
                  "group direct store destination tensor is not registered: "
                  "layer=", layer_id, ", chunk=", chunk_id);
      const int64_t pointer_value = reinterpret_cast<int64_t>(device_ptr);
      pointer_row.push_back(pointer_value);
      flat_host_pointers.push_back(pointer_value);
    }
    host_pointer_rows.push_back(std::move(pointer_row));
  }

  auto pointer_options =
      slot_mapping_full.options().dtype(at::ScalarType::Long);
  torch::Tensor layer_chunk_ptrs_npu =
      torch::tensor(flat_host_pointers, pointer_options)
          .reshape({static_cast<int64_t>(layer_states.size()), num_chunks});
  dense_mla_dsa_group_direct_kv_transfer_fast(
      layer_states, slot_mapping_full, layer_chunk_ptrs_npu,
      chunk_offsets_npu, chunk_sizes_npu, total_tokens,
      lmc_host_interleaved, direction, validate_inputs, fixed_chunk_size);
  return py::make_tuple(host_pointer_rows, layer_chunk_ptrs_npu);
}

PYBIND11_MODULE(c_ops, m) {
#if LMC_HAS_SFA_HOST_DMA
  using lmc::host_dma::Arena;
  using lmc::host_dma::Job;
  using lmc::host_dma::PackTeam;
  using lmc::host_dma::PackTraceFile;
  using lmc::host_dma::SourceTable;
#if LMC_HAS_SFA_TP_HCCL
  using lmc::host_dma::TpExchange;
  py::class_<TpExchange, std::shared_ptr<TpExchange>>(m, "HostDmaTP")
      .def_static("root", []() { return py::bytes(TpExchange::root()); })
      .def_static("mailbox_bytes", &TpExchange::mailbox_bytes)
      .def_property_readonly("fallback_groups", &TpExchange::fallback_groups)
      .def(py::init([](int rank, int world, int n, int width, int k, int pe, const py::bytes &root,
                       torch::Tensor box, torch::Tensor packets, torch::Tensor flag) {
        const auto bytes = TpExchange::mailbox_bytes(world, n, width);
        TORCH_CHECK(box.device().is_cpu() && box.scalar_type() == at::kByte && box.is_contiguous() &&
                    size_t(box.numel()) == bytes && k > 0 && pe > 0 && k <= 16384 && pe <= 16384 &&
                    k % 64 == 0 && pe % 64 == 0 && rank >= 0 && rank < world,
                    "invalid TP KV buffer dimensions");
        const int64_t stride = ((int64_t(n) + world - 1) / world) * width * (k + pe);
        TORCH_CHECK(packets.device().is_privateuseone() && packets.scalar_type() == at::kByte &&
                    packets.is_contiguous() && packets.numel() == (world + 1) * stride &&
                    flag.device() == packets.device() && flag.scalar_type() == at::kLong &&
                    flag.is_contiguous() && flag.numel() >= 8,
                    "invalid TP exchange storage");
        const c10::OptionalDeviceGuard guard(device_of(packets));
        const std::string info = root;
        auto stream = c10_npu::getCurrentNPUStream().stream();
        auto b = reinterpret_cast<uintptr_t>(box.data_ptr());
        auto p = reinterpret_cast<uintptr_t>(packets.data_ptr());
        auto f = reinterpret_cast<uintptr_t>(flag.data_ptr());
        py::gil_scoped_release release;
        return std::make_shared<TpExchange>(rank, world, n, width, k, pe, info, b, p, f,
                                            reinterpret_cast<uintptr_t>(stream));
      }), py::keep_alive<1, 9>(), py::keep_alive<1, 10>(), py::keep_alive<1, 11>());
#endif
  py::class_<SourceTable, std::shared_ptr<SourceTable>>(m, "HostDmaSourceTable")
      .def(py::init<int, int>())
      .def("publish", [](SourceTable &table, const torch::Tensor &values) {
        TORCH_CHECK(values.device().is_cpu() && values.scalar_type() == at::kLong &&
                    values.is_contiguous() && values.dim() == 2 &&
                    values.size(0) == table.rows && values.size(1) == table.lanes,
                    "invalid host DMA binding snapshot");
        table.publish(reinterpret_cast<uintptr_t>(c10_npu::getCurrentNPUStream().stream()),
                      values.data_ptr<int64_t>(), values.numel());
      });
  py::class_<PackTeam, std::shared_ptr<PackTeam>>(m, "HostDmaPackTeam")
      .def(py::init<int, bool>(), py::arg("threads"), py::arg("size_adaptive") = true);
  py::class_<PackTraceFile, std::shared_ptr<PackTraceFile>>(m, "HostDmaPackTrace")
      .def(py::init<const std::string &>());
  py::class_<Arena, std::shared_ptr<Arena>>(m, "HostDmaArena")
      .def(py::init([](int n, int w, int l, int k, int pe, torch::Tensor stage, torch::Tensor words, int streams) {
        const int64_t rows = int64_t(n) * w;
        TORCH_CHECK(Arena::valid_stream_count(streams) && (streams == 1 || !stage.numel()),
                    "Only ring DMA supports multiple streams (1, 2, 4 or 8)");
        const int64_t required_words = 1 + (streams - 1) * (Arena::ready_stride / sizeof(int64_t));
        TORCH_CHECK(n > 0 && w > 0 && rows < INT32_MAX / 8 && k > 0 && pe > 0 &&
                    int64_t(k) + pe < INT32_MAX && stage.scalar_type() == at::kByte &&
                    stage.dim() == 2 && stage.size(0) == l &&
                    (stage.size(1) == 0 ||
                     stage.size(1) == (((rows + 2) * 4 + 63) / 64 * 64 + rows * (int64_t(k) + pe) + 63) / 64 * 64) &&
                    words.scalar_type() == at::kLong && words.numel() >= required_words && stage.is_contiguous() &&
                    words.is_contiguous() && stage.device().is_privateuseone() && stage.device() == words.device() &&
                    !(reinterpret_cast<uintptr_t>(words.data_ptr()) % 64) &&
                    !(reinterpret_cast<uintptr_t>(stage.data_ptr()) % 64), "invalid host DMA staging storage");
        c10::OptionalDeviceGuard guard(device_of(stage));
        auto flag = reinterpret_cast<uintptr_t>(words.data_ptr());
        return std::make_shared<Arena>(n, w, l, k, pe, stage.numel() ? reinterpret_cast<uintptr_t>(stage.data_ptr()) : 0,
                                       flag, streams);
      }), py::arg("lanes"), py::arg("width"), py::arg("layers"), py::arg("k_bytes"), py::arg("pe_bytes"),
          py::arg("stage"), py::arg("words"), py::arg("streams") = 1, py::keep_alive<1, 7>(), py::keep_alive<1, 8>())
      .def("stream_id", &Arena::stream_id)
#if LMC_HAS_SFA_TP_HCCL
      .def("set_tp", &Arena::set_tp, py::keep_alive<1, 2>())
#endif
      .def("stream_ids", &Arena::stream_ids);
  py::class_<Job>(m, "HostDmaJob")
      .def(py::init<std::shared_ptr<Arena>, int, int, int, bool, std::shared_ptr<PackTeam>>(),
           py::arg("arena"), py::arg("lanes"), py::arg("width"), py::arg("layers"),
           py::arg("diagnostics"), py::arg("pack_team") = nullptr, py::keep_alive<1, 2>())
      .def("begin", [](Job &j, uintptr_t ids, int bytes, uintptr_t counts, const std::vector<uintptr_t> &tables) {
        j.begin(reinterpret_cast<uintptr_t>(c10_npu::getCurrentNPUStream().stream()), ids, bytes, counts, tables);
      })
      .def("set_destinations", [](Job &j, const std::vector<torch::Tensor> &ks, const std::vector<torch::Tensor> &pes) {
        TORCH_CHECK(!ks.empty() && ks.size() == pes.size(), "missing direct scratch planes");
        std::vector<uintptr_t> k, pe;
        std::vector<int64_t> capacities;
        int k_bytes = 0, pe_bytes = 0;
        for (size_t i = 0; i < ks.size(); ++i) {
          const auto &a = ks[i], &b = pes[i];
          TORCH_CHECK(a.dim() == 4 && b.dim() == 4 && a.device().is_privateuseone() &&
                      a.device() == ks[0].device() && b.device() == a.device() && a.is_contiguous() && b.is_contiguous() &&
                      a.size(0) == b.size(0) && a.size(1) == b.size(1), "invalid direct KV destination layout");
          const auto ka = a.size(2)*a.size(3)*a.element_size(), pb = b.size(2)*b.size(3)*b.element_size();
          TORCH_CHECK(ka > 0 && ka < INT32_MAX && pb > 0 && pb < INT32_MAX &&
                      (!i || (ka == k_bytes && pb == pe_bytes)), "direct KV row sizes differ");
          k_bytes = ka; pe_bytes = pb;
          k.push_back(reinterpret_cast<uintptr_t>(a.data_ptr()));
          pe.push_back(reinterpret_cast<uintptr_t>(b.data_ptr()));
          capacities.push_back(a.size(0)*a.size(1));
        }
        j.set_destinations(k, pe, capacities, k_bytes, pe_bytes);
      }, py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
      .def("begin_direct", [](Job &j, uintptr_t ids, int bytes, uintptr_t counts, const std::vector<uintptr_t> &tables,
                              uintptr_t slots, int slot_bytes) {
        j.begin(reinterpret_cast<uintptr_t>(c10_npu::getCurrentNPUStream().stream()), ids, bytes, counts, tables,
                slots, slot_bytes);
      })
      .def("begin_ring", [](Job &j, uintptr_t ids, uintptr_t header, const std::vector<uintptr_t> &tables) {
        j.begin(reinterpret_cast<uintptr_t>(c10_npu::getCurrentNPUStream().stream()),
                ids, sizeof(int32_t), header, tables, 0, 0, true);
      })
      .def("set_source_table", &Job::set_source_table)
      .def("set_pack_trace", &Job::set_pack_trace)
#if LMC_HAS_SFA_TP_HCCL
      .def("enable_tp_row_log", &Job::enable_tp_row_log)
      .def("tp_rows", &Job::tp_rows)
#endif
      .def("wait_layer", [](Job &j, int layer) {
        j.wait(reinterpret_cast<uintptr_t>(c10_npu::getCurrentNPUStream().stream()), layer);
      })
      .def("dma_ranges", &Job::dma_ranges)
      .def("h2d_api_calls", &Job::h2d_api_calls)
      .def("miss_id_d2h", &Job::miss_id_d2h, "Ring miss-ID bytes transferred and worker wait in microseconds")
      .def("scatter", [](Job &j, int layer, int64_t limit, torch::Tensor stage, torch::Tensor slots,
                         torch::Tensor k, torch::Tensor pe) {
        TORCH_CHECK(k.dim() == 4 && pe.dim() == 4 && stage.scalar_type() == at::kByte &&
                    (slots.scalar_type() == at::kLong || slots.scalar_type() == at::kInt) &&
                    k.device().type() == c10::DeviceType::PrivateUse1 && k.device() == pe.device() &&
                    k.device() == slots.device() && k.device() == stage.device() && k.is_contiguous() &&
                    pe.is_contiguous() && slots.is_contiguous() && stage.is_contiguous() &&
                    k.size(0) == pe.size(0) && k.size(1) == pe.size(1) &&
                    slots.numel() > 0 && slots.numel() < INT32_MAX / 8,
                    "Invalid host DMA scatter layout");
        c10::OptionalDeviceGuard guard(device_of(k));
        const auto cores = sparse_copy_cores(slots.numel(), 1, false, limit);
        auto stream = c10_npu::getCurrentNPUStream().stream();
        j.wait(reinterpret_cast<uintptr_t>(stream), layer);
        lmc::launch_host_dma_scatter(stream, cores, slots.scalar_type() == at::kLong,
            static_cast<uint8_t *>(stage.data_ptr()), static_cast<uint8_t *>(slots.data_ptr()),
            static_cast<uint8_t *>(k.data_ptr()), static_cast<uint8_t *>(pe.data_ptr()), slots.numel(),
            k.size(2) * k.size(3) * k.element_size(), pe.size(2) * pe.size(3) * pe.element_size(),
            k.size(0) * k.size(1));
      })
      .def("last_sample", &Job::last_sample)
      .def("h2d_time_us", &Job::h2d_time_us);
#endif
  m.attr("INDEXER_C8_BLOCK_MAP_ABI") = 1;
  m.attr("RESIDENT_INDEXER_ABI") = 1;
  py::class_<lmc::IndexerC8State>(m, "IndexerC8State")
      .def(py::init<torch::Tensor, c10::optional<torch::Tensor>, int64_t, c10::optional<torch::Tensor>, int64_t>(),
           py::arg("keys"), py::arg("scales") = c10::nullopt, py::arg("slot_factor") = 1,
           py::arg("block_map") = c10::nullopt, py::arg("logical_blocks") = 0);
  py::class_<lmc::IndexerC8GroupState>(m, "IndexerC8GroupState")
      .def(py::init<std::vector<lmc::IndexerC8State>>());
  m.def("indexer_c8_group_transfer_prepared", &lmc::indexer_c8_group_transfer_prepared,
        py::arg("state"), py::arg("packet_ptrs"), py::arg("chunk_offsets"),
        py::arg("chunk_counts"), py::arg("slot_mapping"),
        py::arg("chunk_capacity"), py::arg("from_npu"),
        py::arg("fixed_chunks") = false,
        py::call_guard<py::gil_scoped_release>());
  m.def("indexer_c8_transfer_prepared", &lmc::indexer_c8_transfer_prepared,
        py::arg("state"), py::arg("packet_ptrs"), py::arg("chunk_offsets"),
        py::arg("chunk_counts"), py::arg("slot_mapping"),
        py::arg("chunk_capacity"), py::arg("from_npu"),
        py::arg("fixed_chunks") = false,
        py::call_guard<py::gil_scoped_release>());
  // Test-only entry point. Production calls keep using the untimed function.
  m.def("layerwise_prefill_dma_copy_diagnose",
        [](const std::vector<std::tuple<uintptr_t, uintptr_t, size_t>> &copies,
           bool device_to_host) {
          using Clock = std::chrono::steady_clock;
          std::vector<double> copy_us(copies.size());
          double stream_us;
          uintptr_t stream_address;
          {
            const auto start = Clock::now();
            const auto stream = c10_npu::getCurrentNPUStream().stream();
            stream_us = std::chrono::duration<double, std::micro>(
                Clock::now() - start).count();
            stream_address = reinterpret_cast<uintptr_t>(stream);
            const auto kind = device_to_host ? ACL_MEMCPY_DEVICE_TO_HOST
                                             : ACL_MEMCPY_HOST_TO_DEVICE;
            py::gil_scoped_release release;
            for (size_t i = 0; i < copies.size(); ++i) {
              const auto &[dst, src, bytes] = copies[i];
              const auto before = Clock::now();
              const aclError status = aclrtMemcpyAsync(
                  reinterpret_cast<void *>(dst), bytes,
                  reinterpret_cast<void *>(src), bytes, kind, stream);
              copy_us[i] = std::chrono::duration<double, std::micro>(
                  Clock::now() - before).count();
              TORCH_CHECK(status == ACL_ERROR_NONE,
                          "Diagnostic DMA submission failed: ret=", status,
                          " segment=", i, " bytes=", bytes);
            }
          }
          return py::make_tuple(stream_us, stream_address, copy_us);
        }, py::arg("copies"), py::arg("device_to_host"));
  m.def("layerwise_prefill_dma_copy",
        [](const std::vector<std::tuple<uintptr_t, uintptr_t, size_t>> &copies,
           bool device_to_host) {
          const auto stream = c10_npu::getCurrentNPUStream().stream();
          const auto kind = device_to_host ? ACL_MEMCPY_DEVICE_TO_HOST
                                           : ACL_MEMCPY_HOST_TO_DEVICE;
          py::gil_scoped_release release;
          for (const auto &[dst, src, bytes] : copies) {
            const aclError status = aclrtMemcpyAsync(
                reinterpret_cast<void *>(dst), bytes,
                reinterpret_cast<void *>(src), bytes, kind, stream);
            TORCH_CHECK(status == ACL_ERROR_NONE,
                        "Layerwise prefill DMA submission failed: ret=", status,
                        " bytes=", bytes);
          }
        },
        py::arg("copies"), py::arg("device_to_host"));
  m.def("dense_mla_dsa_group_direct_kv_transfer_prepared",
        [](const py::sequence &objects, torch::Tensor &slots,
           torch::Tensor &pointers, torch::Tensor &offsets,
           torch::Tensor &sizes, int64_t tokens, bool interleaved,
           bool validate, int64_t fixed_chunk_size) {
          std::vector<SparseDirectLayerState> states;
          states.reserve(py::len(objects));
          for (const py::handle object : objects) {
            states.push_back(py::cast<SparseDirectLayerState &>(object));
          }
          // Python sequence conversion requires the GIL. The launch below
          // only uses retained C++ states/tensors and must not block Python
          // lookup/completion threads while submitting every layer.
          py::gil_scoped_release release;
          dense_mla_dsa_group_direct_kv_transfer_fast(
              states, slots, pointers, offsets, sizes, tokens,
              interleaved, true, validate, fixed_chunk_size);
        });
  m.def(
      "get_device_ptr",
      [](uintptr_t ptr_addr, size_t required_size) {
        return reinterpret_cast<uintptr_t>(get_device_ptr(
            reinterpret_cast<void *>(ptr_addr), required_size));
      },
      py::arg("ptr_addr"), py::arg("required_size") = 1);
  m.def("register_mapping",
        [](uintptr_t host_ptr, uintptr_t dev_ptr, size_t size) {
          return reinterpret_cast<uintptr_t>(
              register_mapping(reinterpret_cast<void *>(host_ptr),
                               reinterpret_cast<void *>(dev_ptr), size));
        });
  m.def("unregister_ptr", [](uintptr_t ptr_addr) {
    return unregister_ptr(reinterpret_cast<void *>(ptr_addr));
  });
  m.def("alloc_pinned_ptr", &alloc_pinned_ptr,
        py::call_guard<py::gil_scoped_release>());
  m.def("free_pinned_ptr", &free_pinned_ptr);
  m.def("alloc_pinned_numa_ptr", &alloc_pinned_numa_ptr,
        py::call_guard<py::gil_scoped_release>());
  m.def("free_pinned_numa_ptr", &free_pinned_numa_ptr);
  m.def("alloc_shm_pinned_ptr", &alloc_shm_pinned_ptr,
        py::arg("size"), py::arg("shm_name"),
        py::arg("interleave_nodes") = std::vector<int>{},
        py::call_guard<py::gil_scoped_release>());
  m.def("attach_shm_pinned_ptr", &attach_shm_pinned_ptr,
        py::arg("size"), py::arg("shm_name"), py::arg("writable") = true,
        py::call_guard<py::gil_scoped_release>());
  m.def("free_shm_pinned_ptr", &free_shm_pinned_ptr,
        py::call_guard<py::gil_scoped_release>());
  m.def("detach_shm_pinned_ptr", &detach_shm_pinned_ptr,
        py::call_guard<py::gil_scoped_release>());
  m.def("unlink_shm", &unlink_shm, py::call_guard<py::gil_scoped_release>());
  m.def("multi_layer_kv_transfer", &multi_layer_kv_transfer);
  m.def("fused_multi_layer_kv_transfer", &fused_multi_layer_kv_transfer);
  m.def("multi_layer_kv_transfer_310p", &multi_layer_kv_transfer_310p);
  m.def("single_layer_kv_transfer", &single_layer_kv_transfer_wrapper,
        py::arg("lmc_key_value_cache"), py::arg("vllm_kv_caches"),
        py::arg("slot_mapping"), py::arg("direction"),
        py::arg("kvcache_format_raw"), py::arg("token_major") = false,
        py::arg("vllm_two_major") = false, py::arg("k_hidden_dims") = 0,
        py::arg("v_hidden_dims") = 0, py::arg("dsa_hidden_dims") = 0);
  m.def("batched_fused_single_layer_kv_transfer",
        &batched_fused_single_layer_kv_transfer_wrapper,
        py::arg("lmc_tensors"), py::arg("staging_cache"),
        py::arg("vllm_kv_caches"), py::arg("slot_mapping_full"),
        py::arg("chunk_offsets"), py::arg("chunk_sizes"), py::arg("direction"),
        py::arg("kvcache_format_raw"), py::arg("token_major") = false,
        py::arg("vllm_two_major") = false, py::arg("k_hidden_dims") = 0,
        py::arg("v_hidden_dims") = 0, py::arg("dsa_hidden_dims") = 0);
  m.def("sparse_single_layer_kv_transfer",
        &sparse_single_layer_kv_transfer_wrapper, py::arg("lmc_key_value_cache"),
        py::arg("vllm_kv_caches"), py::arg("slot_mapping_packed"),
        py::arg("selected_token_idx"), py::arg("kvcache_format_raw"),
        py::arg("token_major") = false, py::arg("vllm_two_major") = false,
        py::arg("k_hidden_dims") = 0, py::arg("v_hidden_dims") = 0,
        py::arg("dsa_hidden_dims") = 0);
  m.def("batched_fused_sparse_single_layer_kv_transfer",
        &batched_fused_sparse_single_layer_kv_transfer_wrapper,
        py::arg("lmc_tensors"), py::arg("staging_cache"),
        py::arg("vllm_kv_caches"), py::arg("slot_mapping_packed"),
        py::arg("selected_token_idx"), py::arg("chunk_offsets"),
        py::arg("chunk_sizes"), py::arg("kvcache_format_raw"),
        py::arg("token_major") = false, py::arg("vllm_two_major") = false,
        py::arg("k_hidden_dims") = 0, py::arg("v_hidden_dims") = 0,
        py::arg("dsa_hidden_dims") = 0, py::arg("sparse_indices_cpu") = py::none());
  m.def("sparse_mla_dsa_batched_direct_kv_transfer",
        &sparse_mla_dsa_batched_direct_kv_transfer_wrapper,
        py::arg("lmc_tensors"), py::arg("vllm_kv_caches"),
        py::arg("slot_mapping_packed"), py::arg("selected_token_idx"),
        py::arg("chunk_size"), py::arg("total_tokens"),
        py::arg("kvcache_format_raw"), py::arg("token_major") = false,
        py::arg("vllm_two_major") = false, py::arg("k_hidden_dims") = 0,
        py::arg("v_hidden_dims") = 0, py::arg("dsa_hidden_dims") = 0,
        py::arg("lmc_host_interleaved") = false,
        py::arg("chunk_ptrs_npu") = py::none(),
        py::arg("selected_token_counts") = py::none());
  py::class_<SparseDirectLayerState>(m, "SparseDirectLayerState");
  py::class_<SparseDirectDestinationState>(m, "SparseDirectDestinationState");
  m.def("prepare_sparse_direct_layer_state",
        &prepare_sparse_direct_layer_state_wrapper,
        py::arg("lmc_layout_sample"), py::arg("vllm_kv_caches"),
        py::arg("slot_mapping_ref"), py::arg("token_major"),
        py::arg("vllm_two_major"), py::arg("kvcache_format_raw"),
        py::arg("k_hidden_dims"), py::arg("v_hidden_dims"),
        py::arg("dsa_hidden_dims"), py::arg("lmc_num_tokens"));
  m.def("sparse_mla_dsa_batched_direct_kv_transfer_fast",
        &sparse_mla_dsa_batched_direct_kv_transfer_fast_wrapper,
        py::arg("layer_state"), py::arg("slot_mapping_packed"),
        py::arg("selected_token_idx"), py::arg("chunk_ptrs_npu"),
        py::arg("chunk_size"), py::arg("total_tokens"),
        py::arg("lmc_host_interleaved"), py::arg("validate_inputs") = false,
        py::arg("selected_token_counts") = py::none());
  m.def("prepare_sparse_direct_destination_state",
        &prepare_sparse_direct_destination_state_wrapper,
        py::arg("vllm_kv_caches"), py::arg("slot_mapping_ref"),
        py::arg("kvcache_format_raw"), py::arg("k_hidden_dims"),
        py::arg("v_hidden_dims"), py::arg("dsa_hidden_dims"));
  m.def("sparse_mla_dsa_batched_direct_kv_transfer_prepared",
        &sparse_mla_dsa_batched_direct_kv_transfer_prepared_wrapper,
        py::arg("destination_state"), py::arg("slot_mapping_packed"),
        py::arg("selected_token_idx"), py::arg("chunk_ptrs_npu"),
        py::arg("chunk_size"), py::arg("total_tokens"),
        py::arg("lmc_host_interleaved"),
        py::arg("selected_token_counts") = py::none(),
        py::arg("diagnostic_layer_id") = -1);
  py::class_<SparsePrefetchGate, std::shared_ptr<SparsePrefetchGate>>(m, "SparsePrefetchGate")
      .def(py::init<const torch::Tensor &, int32_t>(), py::arg("word"), py::arg("layer") = 0)
      .def("set_open", &SparsePrefetchGate::set_open)
      .def("set_limit", &SparsePrefetchGate::set_limit);
  m.def("fused_prompt_prewarm", &fused_prompt_prewarm, py::arg("metadata"),
        py::arg("layers"), py::arg("chunks"), py::arg("chunk_size"),
        py::arg("k_bytes"), py::arg("pe_bytes"));
  m.def("sparse_graph_kv_transfer", &sparse_graph_kv_transfer,
        py::arg("destination_state"), py::arg("slots"), py::arg("selected"),
        py::arg("counts"), py::arg("ptrs"), py::arg("limits"), py::arg("chunk_size"),
        py::arg("max_aiv_cores") = 0, py::arg("pieces") = 1, py::arg("gate_word") = py::none(),
        py::arg("admission") = py::none(), py::arg("copy_plan") = py::none(),
        py::arg("tp_packet") = py::none(), py::arg("tp_rank") = -1, py::arg("tp_ready") = py::none());
  m.def("publish_sparse_copy_plan", &publish_sparse_copy_plan, py::arg("counts"), py::arg("dense_counts"),
        py::arg("limits"), py::arg("plan"), py::arg("row_width"), py::arg("pieces"), py::arg("max_aiv_cores"));
  m.def("set_sparse_graph_prefetch_allowed", &set_sparse_graph_prefetch_allowed,
        py::arg("gate_word"), py::arg("allowed"));
  m.def("dense_mla_dsa_batched_direct_kv_transfer",
        &dense_mla_dsa_batched_direct_kv_transfer_wrapper,
        py::arg("lmc_tensors"), py::arg("vllm_kv_caches"),
        py::arg("slot_mapping_full"), py::arg("chunk_offsets_npu"),
        py::arg("chunk_sizes_npu"), py::arg("total_tokens"),
        py::arg("kvcache_format_raw"), py::arg("token_major") = false,
        py::arg("vllm_two_major") = false, py::arg("k_hidden_dims") = 0,
        py::arg("v_hidden_dims") = 0, py::arg("dsa_hidden_dims") = 0,
        py::arg("lmc_host_interleaved") = false,
        py::arg("direction") = false, py::arg("chunk_ptrs_npu") = py::none(),
        py::arg("fixed_chunk_size") = 0);
  m.def("dense_mla_dsa_batched_direct_kv_transfer_fast",
        &dense_mla_dsa_batched_direct_kv_transfer_fast_wrapper,
        py::arg("layer_state"), py::arg("slot_mapping_full"),
        py::arg("chunk_ptrs_npu"), py::arg("chunk_offsets_npu"),
        py::arg("chunk_sizes_npu"), py::arg("total_tokens"),
        py::arg("lmc_host_interleaved"), py::arg("direction"),
        py::arg("validate_inputs") = false, py::arg("fixed_chunk_size") = 0);
  m.def("dense_mla_dsa_batched_direct_kv_transfer_prepared",
        &dense_mla_dsa_batched_direct_kv_transfer_prepared,
        py::arg("destination_state"), py::arg("slot_mapping_full"),
        py::arg("chunk_ptrs_npu"), py::arg("chunk_offsets_npu"),
        py::arg("chunk_sizes_npu"), py::arg("total_tokens"),
        py::arg("lmc_host_interleaved"),
        py::arg("validate_inputs") = false, py::arg("fixed_chunk_size") = 0);
  m.def("dense_mla_dsa_group_direct_kv_transfer_fast",
        &dense_mla_dsa_group_direct_kv_transfer_fast_wrapper,
        py::arg("layer_states"), py::arg("layer_tensors"),
        py::arg("slot_mapping_full"), py::arg("chunk_offsets_npu"),
        py::arg("chunk_sizes_npu"), py::arg("total_tokens"),
        py::arg("lmc_host_interleaved"), py::arg("direction"),
        py::arg("validate_inputs") = false, py::arg("fixed_chunk_size") = 0);
  m.def("multi_layer_kv_transfer_unilateral",
        &multi_layer_kv_transfer_unilateral);
  m.def("load_and_reshape_flash", &load_and_reshape_flash);
  m.def("reshape_and_cache_back_flash", &reshape_and_cache_back_flash);
  m.def("encode_fast_new", &encode_ascend_new);
  m.def("decode_fast_new", &decode_ascend_new);
  m.def("decode_fast_prefsum", &decode_ascend_prefsum);
  m.def("calculate_cdf", &calculate_cdf);
  m.def("rotary_embedding_k_fused", &rotary_embedding_k_fused);
  m.def("get_gpu_pci_bus_id", &get_npu_pci_bus_id);
}
