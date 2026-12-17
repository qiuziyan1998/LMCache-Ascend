# SPDX-License-Identifier: Apache-2.0
"""CPU tests for graph source tables; native capture is tested separately."""

import ast
import ctypes
import importlib.util
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call as mock_call

import pytest
import torch


@pytest.fixture
def transfer_module(monkeypatch):
    calls = []
    modules = {
        "lmcache.v1.gpu_connector.sparse": {"PreparedSparseSource": object},
        "lmcache_ascend.v1.kv_format": {
            "KVCacheFormat": SimpleNamespace(MLA_LATENT=SimpleNamespace(value=5))
        },
        "lmcache_ascend.v1.npu_connector.utils": {
            "prepare_sparse_direct_destination_state": lambda caches, *args: tuple(
                caches
            ),
            "sparse_graph_kv_transfer": lambda *args: calls.append(args),
        },
    }
    for name, attrs in modules.items():
        stub = ModuleType(name)
        stub.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, stub)
    path = (
        Path(__file__).resolve().parents[2]
        / "lmcache_ascend/v1/npu_connector/sparse_graph.py"
    )
    spec = importlib.util.spec_from_file_location("tested_sparse_graph", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, calls


def make_source(ptrs, counts, total=None):
    return SimpleNamespace(
        chunk_token_counts=tuple(counts),
        total_tokens=sum(counts) if total is None else total,
        layers=(SimpleNamespace(chunk_ptrs_npu=torch.tensor(ptrs, dtype=torch.int64)),),
    )


@pytest.fixture
def host_dma_module(monkeypatch):
    path = (
        Path(__file__).resolve().parents[2]
        / "lmcache_ascend/v1/npu_connector/host_dma.py"
    )
    name = "lmcache_ascend.v1.npu_connector.host_dma"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.mark.parametrize("prefetch_type", [None, "2", "3", "4"])
@pytest.mark.parametrize("setting", [None, "4"])
def test_host_dma_pool_shares_helpers_and_obeys_rank_affinity(
    host_dma_module, monkeypatch, setting, prefetch_type
):
    native = Mock()
    package = ModuleType("lmcache_ascend")
    package.c_ops = native
    monkeypatch.setitem(sys.modules, "lmcache_ascend", package)
    monkeypatch.setattr(
        host_dma_module.os, "sched_getaffinity", lambda _: {2, 3}, raising=False
    )
    if setting is None:
        monkeypatch.delenv("VLLM_ASCEND_SFA_HOST_PACK_THREADS", raising=False)
    else:
        monkeypatch.setenv("VLLM_ASCEND_SFA_HOST_PACK_THREADS", setting)
    if prefetch_type is None:
        monkeypatch.delenv("VLLM_ASCEND_SFA_PREFETCH_TYPE", raising=False)
    else:
        monkeypatch.setenv("VLLM_ASCEND_SFA_PREFETCH_TYPE", prefetch_type)
    pool = host_dma_module.HostDmaPool(int(setting or (16 if prefetch_type else 4)))
    assert pool.pack_threads == 2
    edge = SimpleNamespace(
        stream=object(),
        transfer=Mock(request_capacity=2, host_dma_lanes=torch.empty(2)),
        destinations=tuple(torch.empty(1, 2, 1, d) for d in (512, 64)),
    )
    single = pool.group((edge,), 8, single_thread_pack=True)
    native.HostDmaPackTeam.assert_not_called()
    shared = pool.group((edge,), 8)
    pool.group((edge,), 16)
    assert shared.storage is single.storage and native.HostDmaArena.call_count == 2
    native.HostDmaPackTeam.assert_called_once_with(
        2, setting is None and prefetch_type is None
    )
    assert len(native.HostDmaJob.call_args_list[0].args) == 5
    assert all(
        call.args[-1] is native.HostDmaPackTeam.return_value
        for call in native.HostDmaJob.call_args_list[1:]
    )
    with pytest.raises(ValueError, match="positive"):
        host_dma_module.HostDmaPool(0)


@pytest.mark.parametrize("streams", [1, 2, 4, 8])
def test_host_dma_ring_streams_share_packets_and_have_separate_flags(host_dma_module, monkeypatch, streams):
    native = Mock()
    monkeypatch.setitem(sys.modules, "lmcache_ascend", SimpleNamespace(c_ops=native))
    monkeypatch.delenv("LMCACHE_ASCEND_SFA_HOST_PACK_TRACE_DIR", raising=False)
    edge = SimpleNamespace(
        stream=object(),
        transfer=Mock(request_capacity=16, host_dma_lanes=torch.empty(16)),
        destinations=tuple(torch.empty(1, 2, 1, d) for d in (512, 64)),
    )
    pool = host_dma_module.HostDmaPool(1, ring=True, dma_streams=streams)
    first = pool.group((edge,) * 3, 4096, direct=True)
    second = pool.group((edge,) * 3, 4096, direct=True)
    assert first.storage is second.storage and native.HostDmaArena.call_count == 1
    args = native.HostDmaArena.call_args.args
    assert args[:3] == (16, 4096, 3) and args[5].numel() == 0
    assert args[6].numel() >= 1 + (streams - 1) * 8
    assert args[7:] == (() if streams == 1 else (streams,))


@pytest.mark.parametrize("ring,streams", [(False, 4), (True, 0), (True, 3), (True, 16)])
def test_host_dma_rejects_invalid_counts_before_capture(host_dma_module, ring, streams):
    with pytest.raises(ValueError, match="ring DMA"):
        host_dma_module.HostDmaPool(1, ring=ring, dma_streams=streams)


@pytest.mark.parametrize("ring,rank,enabled", [(True, 0, True), (True, 1, True), (True, 2, False), (False, 1, False)])
def test_host_pack_trace_is_rank_local_and_keeps_graph_diagnostics_off(
    host_dma_module, monkeypatch, tmp_path, ring, rank, enabled
):
    native = Mock()
    monkeypatch.setitem(sys.modules, "lmcache_ascend", SimpleNamespace(c_ops=native))
    monkeypatch.setitem(sys.modules, "vllm.distributed", SimpleNamespace(get_tensor_model_parallel_rank=lambda: rank))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setenv("LMCACHE_ASCEND_SFA_HOST_PACK_TRACE_DIR", str(tmp_path))
    pool = host_dma_module.HostDmaPool(1, ring=ring)
    edge = SimpleNamespace(
        stream=object(), transfer=Mock(request_capacity=2, host_dma_lanes=torch.zeros(2)),
        destinations=tuple(torch.empty(3, 8, 1, d) for d in (512, 64)),
    )
    if ring:
        pool.source_tables[2] = SimpleNamespace(native=Mock(), layer_ids=(53,), row_by_transfer={id(edge.transfer): 0})
    group = pool.group([edge], 8, direct=True)
    assert native.HostDmaJob.call_args.args[4] is False
    if enabled:
        name = Path(native.HostDmaPackTrace.call_args.args[0])
        assert name.parent == tmp_path and name.name.startswith(f"sfa-pack-tp{rank}-")
        group.job.set_pack_trace.assert_called_once_with(native.HostDmaPackTrace.return_value, [53])
    else:
        native.HostDmaPackTrace.assert_not_called()
        group.job.set_pack_trace.assert_not_called()


def test_direct_scratch_downloads_slots_and_joins_without_a_scatter(
    host_dma_module, monkeypatch
):
    native = Mock()
    package = ModuleType("lmcache_ascend")
    package.c_ops = native
    monkeypatch.setitem(sys.modules, "lmcache_ascend", package)
    pool = host_dma_module.HostDmaPool(1)
    stream = object()
    edges = [
        SimpleNamespace(
            stream=stream,
            transfer=Mock(request_capacity=2, host_dma_lanes=torch.zeros(2)),
            destinations=tuple(torch.empty(3, 8, 1, d) for d in (512, 64)),
        )
        for _ in range(4)
    ]
    group = pool.group(edges, 8, direct=True)
    assert group.storage[0].numel() == 0
    ids = torch.zeros(2, 8, dtype=torch.int32)
    counts = torch.zeros(2, dtype=torch.int32)
    slots = ids.long()
    group.begin((ids, counts, slots))
    group.job.begin_direct.assert_called_once_with(
        ids.data_ptr(), 4, counts.data_ptr(), group.handles, slots.data_ptr(), 8
    )
    k, pe = group.job.set_destinations.call_args.args
    assert [v.data_ptr() for v in k] == [e.destinations[0].data_ptr() for e in edges]
    assert [v.data_ptr() for v in pe] == [e.destinations[1].data_ptr() for e in edges]
    for i, edge in enumerate(edges):
        group.complete_layer(i, edge)
    assert [call.args for call in group.job.wait_layer.call_args_list] == [
        (0,),
        (1,),
        (2,),
        (3,),
    ]
    group.job.scatter.assert_not_called()


def test_host_dma_descriptor_keeps_real_cpu_pointer_and_physical_tail(
    transfer_module, host_dma_module
):
    module = host_dma_module
    t = transfer_module[0].SparseGraphTransfer(
        tuple(torch.zeros(2, 16, 1, dim, dtype=torch.bfloat16) for dim in (512, 64)),
        torch.zeros(2, 8, dtype=torch.int64),
        16,
        32,
        2,
    )
    t.enable_host_dma()
    pages = tuple(torch.empty(n * 576, dtype=torch.bfloat16) for n in (16, 13))
    src = make_source([1234, 5678], [16, 10])
    src.layers[0].tensors = pages
    src.host_dma_descriptors, src.host_dma_pointer_loader = None, None
    src.physical_chunk_token_counts = ((16, 13),)
    t.bind_batch((None, src), 0)
    desc = module.source_descriptor(src, 0, 16, 1024, 128)
    assert t.host_dma_lanes.tolist() == [0, desc.data_ptr()]
    assert desc.tolist() == [
        26,
        16,
        pages[0].data_ptr(),
        pages[0].data_ptr() + 16 * 1024,
        pages[1].data_ptr(),
        pages[1].data_ptr() + 13 * 1024,
    ]
    t.bind_batch((src,), 0, lanes=(0, 1))
    assert t.host_dma_lanes.tolist() == [desc.data_ptr(), 0]
    t.clear_source()
    assert t.host_dma_lanes.tolist() == [0, 0]
    src.host_dma_descriptors = None
    src.layers[0].tensors = ()
    src.host_dma_pointer_loader = Mock(
        return_value=torch.tensor([[p.data_ptr() for p in pages]])
    )
    assert torch.equal(module.source_descriptor(src, 0, 16, 1024, 128), desc)
    assert torch.equal(module.source_descriptor(src, 0, 16, 1024, 128), desc)
    src.host_dma_pointer_loader.assert_called_once()


def test_host_dma_all_shared_layers_take_one_asynchronous_table_copy(
    host_dma_module, monkeypatch
):
    # 19 indexers with three DMA consumers each, as in GLM-5.3.
    layers = tuple(i for i in range(76) if i % 4)
    entries = tuple(
        (
            i,
            SimpleNamespace(
                device=torch.device("cpu"),
                chunk_size=16,
                k_bytes=32 + 32 * (i % 2),
                pe_bytes=32,
            ),
        )
        for i in layers
    )
    pool = host_dma_module.HostDmaPool(1)
    pool.register_sources(16, entries)
    table = pool.source_tables[16]
    starts = torch.arange(76 * 2, dtype=torch.int64).reshape(76, 2) * 4096 + 2**55
    source = SimpleNamespace(
        total_tokens=25,
        chunk_token_counts=(16, 10),
        host_dma_descriptors=None,
        physical_chunk_token_counts=tuple((16, 10 + i % 7) for i in range(76)),
        host_dma_pointer_loader=Mock(return_value=starts),
    )
    original_copy = torch.Tensor.copy_
    submissions = []

    def record(dst, src, *, non_blocking=False):
        submissions.append(
            (dst.data_ptr(), dst.numel() * dst.element_size(), non_blocking)
        )
        return original_copy(dst, src, non_blocking=non_blocking)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "copy_", record)
        # A scalar update would enqueue a kernel for every affected layer/lane.
        patch.setattr(
            torch.Tensor, "fill_", Mock(side_effect=AssertionError("per-layer fill"))
        )
        first = table.prepare_upload((None, source))
        table.upload(first)
        saved = first.numpy().copy()
        table.upload(table.prepare_upload((source, None), (0, 1)))
    assert submissions == [(table.device_rows.data_ptr(), 57 * 16 * 8, True)] * 2
    assert (first.numpy() == saved).all()
    source.host_dma_pointer_loader.assert_called_once()
    for row, (layer, transfer) in enumerate(entries):
        ptr, *rest = transfer.host_dma_lanes.tolist()
        assert ptr == saved[row, 1] and not any(rest)
        k0, k1 = starts[layer].tolist()
        assert list((ctypes.c_int64 * 6).from_address(ptr)) == [
            25,
            16,
            k0,
            k0 + 16 * transfer.k_bytes,
            k1,
            k1 + (10 + layer % 7) * transfer.k_bytes,
        ]

    shorter = tuple(
        (
            i,
            SimpleNamespace(
                device=t.device,
                chunk_size=t.chunk_size,
                k_bytes=t.k_bytes,
                pe_bytes=t.pe_bytes,
            ),
        )
        for i, t in entries
    )
    pool.register_sources(2, shorter)
    small = pool.source_tables[2]
    small.upload(small.prepare_upload((source,)))
    assert all(t.host_dma_lanes.data_ptr() % 64 == 0 for _, t in shorter)
    assert all(t.host_dma_lanes.shape == (2,) for _, t in shorter)
    # Different graph capacities share immutable CPU descriptors, not device tables.
    assert small.device_rows.data_ptr() != table.device_rows.data_ptr()
    assert small.device_rows[:, 0].tolist() == table.device_rows[:, 0].tolist()
    with pytest.raises(ValueError, match="request capacity"):
        small.prepare_upload((source, source, source))
    with pytest.raises(ValueError, match="request capacity"):
        small.prepare_upload((source,), (2,))
    bad = SimpleNamespace(**vars(source))
    bad.host_dma_descriptors = None
    bad.physical_chunk_token_counts = tuple((16, 9) for _ in range(76))
    with pytest.raises(ValueError, match="physical chunk extent"):
        small.prepare_upload((bad,), (0,))
    assert small.device_rows[:, 0].tolist() == table.device_rows[:, 0].tolist()
    small.upload(small.prepare_upload(()))
    assert not small.device_rows.any()
    pool.clear()
    assert not pool.source_tables and all(t.host_dma_lanes is None for _, t in entries)


def test_ring_producer_prepares_once_across_capacities_without_publishing(
    host_dma_module, monkeypatch
):
    native = Mock()
    monkeypatch.setitem(
        sys.modules,
        "lmcache_ascend",
        SimpleNamespace(c_ops=SimpleNamespace(HostDmaSourceTable=lambda *args: native)),
    )
    pool = host_dma_module.HostDmaPool(1, ring=True)

    def entries(k_bytes=32):
        return (
            (
                0,
                SimpleNamespace(
                    device=torch.device("cpu"),
                    max_tokens=64,
                    chunk_size=16,
                    k_bytes=k_bytes,
                    pe_bytes=8,
                    validate_source=Mock(),
                ),
            ),
        )

    source = make_source([1024], [12])
    source.host_dma_descriptors, source.physical_chunk_token_counts = None, ()
    source.host_dma_pointer_loader = Mock(return_value=torch.tensor([[1024]]))
    for capacity in (2, 16):
        pool.register_sources(capacity, entries())
    pool.prepare_ring_source(source)
    source.host_dma_pointer_loader.assert_called_once()
    native.publish.assert_not_called()
    addresses = []
    for table in pool.source_tables.values():
        table.upload(table.prepare_upload((source,)))
        addresses.append(int(table.last_upload[0, 0]))
    assert addresses[0] == addresses[1]
    assert list((ctypes.c_int64 * 4).from_address(addresses[0])) == [12, 16, 1024, 1408]
    assert native.publish.call_count == 2

    different = entries(k_bytes=64)
    pool.register_sources(4, different)
    replacement = make_source([2048], [12])
    replacement.host_dma_descriptors, replacement.physical_chunk_token_counts = None, ()
    replacement.host_dma_pointer_loader = Mock(return_value=torch.tensor([[2048]]))
    pool.prepare_ring_source(replacement)
    replacement.host_dma_pointer_loader.assert_not_called()
    table = pool.source_tables[4]
    stage = table.prepare_upload((replacement,))
    ptr = int(stage[0, 0])
    assert list((ctypes.c_int64 * 4).from_address(ptr)) == [12, 16, 2048, 2816]
    assert native.publish.call_count == 2


def test_concurrent_cold_binds_publish_the_same_live_cpu_descriptor(host_dma_module):
    table_pool = host_dma_module.HostDmaPool(1)
    for capacity in (2, 16):
        transfer = SimpleNamespace(
            device=torch.device("cpu"), chunk_size=16, k_bytes=32, pe_bytes=8
        )
        table_pool.register_sources(capacity, ((0, transfer),))
    barrier = Barrier(2)

    def load():
        barrier.wait(timeout=10)
        return torch.tensor([[1024]])

    src = SimpleNamespace(
        host_dma_descriptors=None,
        host_dma_pointer_loader=load,
        chunk_token_counts=(16,),
        physical_chunk_token_counts=(),
        total_tokens=16,
    )
    with ThreadPoolExecutor(2) as worker:
        stages = list(
            worker.map(
                lambda table: table.prepare_upload((src,)),
                table_pool.source_tables.values(),
            )
        )
    first, second = (int(stage[0, 0]) for stage in stages)
    assert first == second and list((ctypes.c_int64 * 4).from_address(first)) == [
        16,
        16,
        1024,
        1536,
    ]


def make_transfer(module, capacity=1):
    return module.SparseGraphTransfer(
        (torch.zeros((2, 16, 1, 512)), torch.zeros((2, 16, 1, 64))),
        torch.zeros((capacity, 4), dtype=torch.int64),
        256,
        1024,
        request_capacity=capacity,
    )


@pytest.mark.parametrize("cached_pairs", [False, True])
def test_compact_source_uses_physical_rope_offset_and_logical_selection_limit(
    transfer_module, cached_pairs
):
    module, _ = transfer_module
    source = make_source([1000, 2000], [256, 1])
    source.layers += (SimpleNamespace(chunk_ptrs_npu=torch.tensor([3000, 4000])),)
    source.physical_chunk_token_counts = ((256, 4), (256, 3))
    source.pointer_device = torch.device("cpu")
    source.validated_chunk_size = 256
    source.graph_pointer_pairs = None
    transfer = make_transfer(module)
    if cached_pairs:
        module.prepare_source_pointer_pairs(source, 256, transfer.k_bytes)
    for layer, physical_tail in enumerate((4, 3)):
        transfer.bind_batch((source,), layer)
        assert (
            transfer.ptrs[1, 1].item()
            == source.layers[layer].chunk_ptrs_npu[1].item()
            + physical_tail * transfer.k_bytes
        )
        assert transfer.valid_tokens.tolist() == [[257]]
    assert source.total_tokens == 257 and source.chunk_token_counts == (256, 1)


def test_sealed_geometry_skips_repeated_scans_but_keeps_layer_validation(
    transfer_module,
):
    module, _ = transfer_module

    class Counts(tuple):
        def __iter__(self):
            raise AssertionError("sealed geometry was rescanned")

    source = make_source([1000, 2000], [256, 17])
    source.chunk_token_counts = Counts(source.chunk_token_counts)
    source.validated_chunk_size = 256
    transfer = make_transfer(module)
    transfer.bind_batch((source,), 0)
    source.layers[0].chunk_ptrs_npu = torch.zeros(3, dtype=torch.int64)
    with pytest.raises(ValueError, match="physical chunk lengths"):
        transfer.bind_batch((source,), 0)


def test_different_sealed_chunk_size_still_checks_geometry(transfer_module):
    module, _ = transfer_module
    source = make_source([1000, 2000], [128, 17])
    source.validated_chunk_size = 128
    with pytest.raises(ValueError, match="bounded chunk prefix"):
        make_transfer(module).bind_batch((source,), 0)


@pytest.mark.parametrize("counts", [(1,), (256,), (256, 13), (256, 256)])
@pytest.mark.parametrize("k_bytes", [1024, 2048])
def test_prepared_pairs_match_legacy_and_reduce_admission_ops(
    transfer_module, counts, k_bytes
):
    from torch.utils._python_dispatch import TorchDispatchMode

    module, _ = transfer_module
    source = make_source([2**55 + i * 1234567 for i in range(len(counts))], counts)
    source.layers += (
        SimpleNamespace(chunk_ptrs_npu=source.layers[0].chunk_ptrs_npu + 8192),
    )
    source.pointer_device = torch.device("cpu")
    source.validated_chunk_size = 256
    source.graph_pointer_pairs = None
    transfer = make_transfer(module, 4)
    transfer.k_bytes = k_bytes
    expected = []
    for layer in range(2):
        transfer.bind_batch((None, source), layer)
        expected.append(transfer.ptrs.clone())
    module.prepare_source_pointer_pairs(source, 256, k_bytes)
    table = source.graph_pointer_pairs[1]
    module.prepare_source_pointer_pairs(source, 256, k_bytes)
    assert source.graph_pointer_pairs[1] is table

    class CopiesOnly(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func not in (torch.ops.aten.add.out, torch.ops.aten.add_.Tensor)
            return func(*args, **(kwargs or {}))

    for layer in range(2):
        transfer.ptrs.fill_(-1)
        with CopiesOnly():
            transfer.bind_batch((None, source), layer)
        torch.testing.assert_close(transfer.ptrs, expected[layer], rtol=0, atol=0)
        transfer.bind_batch((None,), layer, lanes=(1,))
        assert transfer.ptrs[:, 4:8].eq(0).all()
        assert transfer.valid_tokens[1].item() == 0
    # Another destination precision must use its own offsets, never cached bytes.
    transfer.k_bytes *= 2
    transfer.bind_batch((source,), 0)
    torch.testing.assert_close(
        transfer.ptrs[1, : len(counts)],
        source.layers[0].chunk_ptrs_npu + torch.tensor(counts) * transfer.k_bytes,
        rtol=0,
        atol=0,
    )


def test_pointer_preparation_retains_output_on_submit_failure(
    transfer_module, monkeypatch
):
    module, _ = transfer_module
    source = make_source([1000], [13])
    source.pointer_device = torch.device("cpu")
    source.validated_chunk_size = 256
    source.graph_pointer_pairs = None
    monkeypatch.setattr(module.torch, "add", Mock(side_effect=RuntimeError("submit")))
    with pytest.raises(RuntimeError, match="submit"):
        module.prepare_source_pointer_pairs(source, 256, 1024)
    assert source.graph_pointer_pairs[1].shape == (2, 1, 1)


def test_optional_pointer_allocation_oom_keeps_legacy_binding(
    transfer_module, monkeypatch
):
    module, _ = transfer_module
    source = make_source([1000, 9000], [256, 13])
    source.pointer_device = torch.device("cpu")
    source.validated_chunk_size = 256
    source.graph_pointer_pairs = None
    transfer = make_transfer(module)
    with monkeypatch.context() as patcher:
        patcher.setattr(
            module.torch, "empty", Mock(side_effect=torch.OutOfMemoryError("HBM full"))
        )
        module.prepare_source_pointer_pairs(source, 256, transfer.k_bytes)
    assert source.graph_pointer_pairs is None
    transfer.bind(source, 0)
    torch.testing.assert_close(
        transfer.ptrs[1, :2],
        torch.tensor([1000 + 256 * 2048, 9000 + 13 * 2048]),
        rtol=0,
        atol=0,
    )


def test_78_layer_admission_writes_drop_from_390_to_234(transfer_module):
    from torch.utils._python_dispatch import TorchDispatchMode

    module, _ = transfer_module
    source = make_source([1000, 9000], [256, 13])
    source.layers *= 79  # 78 target layers plus the MTP layer.
    source.pointer_device = torch.device("cpu")
    source.validated_chunk_size = 256
    source.graph_pointer_pairs = None
    transfers = [make_transfer(module, 16) for _ in range(78)]

    class Writes(TorchDispatchMode):
        count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if str(func) in {
                "aten.zero_.default",
                "aten.copy_.default",
                "aten.add.out",
                "aten.add_.Tensor",
                "aten.fill_.Scalar",
            }:
                self.count += 1
            return func(*args, **(kwargs or {}))

    with Writes() as before:
        for layer, transfer in enumerate(transfers):
            transfer.bind_batch((source,), layer, lanes=(0,))
    module.prepare_source_pointer_pairs(source, 256, transfers[0].k_bytes)
    with Writes() as after:
        for layer, transfer in enumerate(transfers):
            transfer.bind_batch((source,), layer, lanes=(0,))
    assert (before.count, after.count) == (390, 234)


def test_aiv_limit_is_per_launch_and_serial_default_is_uncapped(
    transfer_module, monkeypatch
):
    module, _ = transfer_module
    native = Mock()
    monkeypatch.setattr(module, "sparse_graph_kv_transfer", native)
    transfer = make_transfer(module)
    selected, counts, slots = (
        torch.zeros((1, 4), dtype=torch.int32),
        torch.ones(1, dtype=torch.int32),
        torch.zeros((1, 4), dtype=torch.int64),
    )
    transfer.load(selected, counts, slots)
    transfer.load(selected, counts, slots, max_aiv_cores=12)
    gate = torch.empty(1, dtype=torch.int64)
    transfer.load(selected, counts, slots, max_aiv_cores=12, pieces=4, gate_word=gate)
    admission = object()
    transfer.load(selected, counts, slots, pieces=4, admission=admission)
    plan = transfer.allocate_copy_plan(4)
    transfer.load(
        selected, counts, slots, pieces=4, admission=admission, copy_plan=plan
    )
    transfer.load(selected, counts, slots)
    assert [call.kwargs for call in native.call_args_list] == [
        {},
        {"max_aiv_cores": 12},
        {"max_aiv_cores": 12, "pieces": 4, "gate_word": gate},
        {"pieces": 4, "admission": admission},
        {"pieces": 4, "admission": admission, "copy_plan": plan},
        {},
    ]


def test_graph_transfer_wrapper_preserves_default_native_signature():
    path = (
        Path(__file__).resolve().parents[2] / "lmcache_ascend/v1/npu_connector/utils.py"
    )
    fn = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "sparse_graph_kv_transfer"
    )
    native = Mock()
    ns = {"torch": torch, "lmc_ops": SimpleNamespace(sparse_graph_kv_transfer=native)}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
    arguments = (object(),) * 6 + (1024,)
    ns[fn.name](*arguments)
    ns[fn.name](*arguments, max_aiv_cores=12)
    ns[fn.name](*arguments, max_aiv_cores=12, pieces=16)
    gate = torch.empty(1, dtype=torch.int64)
    ns[fn.name](*arguments, max_aiv_cores=12, pieces=8, gate_word=gate)
    admission = object()
    ns[fn.name](*arguments, pieces=16, admission=admission)
    plan = object()
    ns[fn.name](
        *arguments, max_aiv_cores=20, pieces=16, admission=admission, copy_plan=plan
    )
    assert native.call_args_list == [
        mock_call(*arguments),
        mock_call(*arguments, 12),
        mock_call(*arguments, 12, 16),
        mock_call(*arguments, 12, 8, gate),
        mock_call(*arguments, 0, 16, None, admission),
        mock_call(*arguments, 20, 16, None, admission, plan),
    ]


def test_plan_publisher_uses_live_limits(transfer_module, monkeypatch):
    module, _ = transfer_module
    transfer = make_transfer(module, capacity=3)
    native = Mock()
    stub = SimpleNamespace(c_ops=SimpleNamespace(publish_sparse_copy_plan=native))
    monkeypatch.setitem(sys.modules, "lmcache_ascend", stub)
    raw = torch.empty((3, 16), dtype=torch.int32)[:, 0]
    dense = torch.empty(3, dtype=torch.int32)
    plan = transfer.allocate_copy_plan(16)
    assert plan.shape == (3 + 4 * 16,) and plan.dtype == torch.int32
    transfer.publish_copy_plan(raw, dense, plan, 4096, 16, 20)
    native.assert_called_once_with(
        raw, dense, transfer.valid_tokens, plan, 4096, 16, 20
    )


def test_tail_growth_and_request_replacement_keep_addresses(transfer_module):
    module, _ = transfer_module
    transfer = make_transfer(module)
    addresses = (transfer.ptrs.data_ptr(), transfer.valid_tokens.data_ptr())
    transfer.bind(make_source([1000], [13]), 0)
    assert transfer.ptrs[1, 0] == 1000 + 13 * 512 * 4
    transfer.bind(make_source([2000, 3000], [256, 17]), 0)
    assert transfer.ptrs[1, 1] == 3000 + 17 * 512 * 4
    assert transfer.valid_tokens == 273
    transfer.bind(make_source([9000], [256]), 0)
    assert torch.equal(transfer.ptrs[0], torch.tensor([9000, 0, 0, 0]))
    assert addresses == (transfer.ptrs.data_ptr(), transfer.valid_tokens.data_ptr())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "counts,total",
    [([1], 1), ([256], 17), ([256, 1], 257), ([256, 255], 500), ([256, 256], 263)],
)
def test_bind_uses_device_pointer_arithmetic_without_count_upload(
    transfer_module,
    monkeypatch,
    dtype,
    counts,
    total,
):
    module, _ = transfer_module
    transfer = module.SparseGraphTransfer(
        (
            torch.zeros((2, 16, 1, 512), dtype=dtype),
            torch.zeros((2, 16, 1, 64), dtype=dtype),
        ),
        torch.zeros((1, 4), dtype=torch.int64),
        256,
        1024,
    )
    source = make_source(
        [2**55 + i * 1234567 for i in range(len(counts))], counts, total
    )
    expected = source.layers[0].chunk_ptrs_npu + torch.tensor(counts) * transfer.k_bytes
    addresses = (transfer.ptrs.data_ptr(), transfer.valid_tokens.data_ptr())
    with monkeypatch.context() as patcher:
        patcher.setattr(
            module.torch,
            "tensor",
            Mock(side_effect=AssertionError("CPU count tensor upload")),
        )
        transfer.bind(source, 0)
    torch.testing.assert_close(
        transfer.ptrs[1, : len(counts)], expected, rtol=0, atol=0
    )
    assert transfer.valid_tokens.item() == total
    assert transfer.ptrs[:, len(counts) :].eq(0).all()
    assert addresses == (transfer.ptrs.data_ptr(), transfer.valid_tokens.data_ptr())


def test_load_passes_live_inputs_once_without_tensor_preprocessing(transfer_module):
    module, calls = transfer_module
    transfer = make_transfer(module)
    transfer.bind(make_source([1000], [13]), 0)
    selected = torch.tensor([[0, 12, 13, -1]])
    counts = torch.tensor([4], dtype=torch.int32)
    slots = torch.tensor([[1, 2, 3, 4]])
    from torch.utils._python_dispatch import TorchDispatchMode

    class NoTensorOps(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            pytest.fail(f"Graph load added a preprocessing operator: {func}")

    with NoTensorOps():
        transfer.load(selected, counts, slots)
    assert len(calls) == 1
    state, sent_slots, sent_selected, sent_counts, ptrs, limits, chunk = calls[0]
    assert state is transfer.state and len(state) == 2
    assert sent_slots is slots and sent_selected is selected and sent_counts is counts
    assert ptrs is transfer.ptrs and limits is transfer.valid_tokens and chunk == 256
    # Invalid/empty selections are interpreted by the fused device kernel, not
    # by separately launched masks/conversions. No host data read is required.
    transfer.clear_source()
    transfer.load(selected, counts.zero_(), slots)
    assert calls[-1][4] is transfer.ptrs and calls[-1][5].eq(0).all()
    assert len(calls) == 2


@pytest.mark.parametrize(
    "counts,total",
    [([13, 256], 269), ([256] * 5, 1280), ([257], 257), ([256], 257), ([], 0)],
)
def test_invalid_source_is_rejected_before_replay(transfer_module, counts, total):
    module, _ = transfer_module
    transfer = make_transfer(module)
    with pytest.raises(ValueError, match="bounded chunk prefix"):
        transfer.bind(make_source([1000] * len(counts), counts, total), 0)


def test_native_graph_setup_initializes_npu_before_pinned_allocation():
    """Check the native test's bootstrap order without importing torch_npu."""
    path = Path(__file__).with_name("test_sparse_graph_transfer_npu.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    native_test = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "test_one_capture_replays_live_topk_and_growing_cpu_history"
    )
    # Execute the actual setup through the first pinned allocation. Imports
    # and NPU calls are stubbed; the real device behavior stays in the NPU test.
    setup_statements = []
    for statement in native_test.body:
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            continue
        setup_statements.append(statement)
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "allocator"
            for target in statement.targets
        ):
            break
    else:
        pytest.fail("Native graph test has no pinned allocator setup")

    runtime = Mock()
    runtime.device.return_value = "npu:0"
    namespace = {
        "__file__": str(path),
        "Path": Path,
        "sys": SimpleNamespace(path=[]),
        "torch": runtime,
        "ensure_ascend_host_memory_registered": Mock(),
        "PinMemoryAllocator": runtime.host_allocator,
    }
    setup = ast.Module(body=setup_statements, type_ignores=[])
    exec(compile(setup, str(path), "exec"), namespace)
    runtime.assert_has_calls(
        [
            mock_call.npu.set_device("npu:0"),
            mock_call.zeros(1, device="npu:0"),
            mock_call.npu.synchronize(),
            mock_call.host_allocator(64 * 1024 * 1024),
        ]
    )


@pytest.mark.parametrize("capacity", [4, 8, 12, 16])
def test_batch_lanes_never_read_another_request_or_padding(transfer_module, capacity):
    module, calls = transfer_module
    transfer = module.SparseGraphTransfer(
        (torch.zeros((32, 16, 1, 512)), torch.zeros((32, 16, 1, 64))),
        torch.zeros((capacity, 4), dtype=torch.int64),
        256,
        1024,
        request_capacity=capacity,
    )
    source_a = make_source([1000], [13])
    source_b = make_source([2000, 3000], [256, 17])
    addresses = (transfer.ptrs.data_ptr(), transfer.valid_tokens.data_ptr())
    transfer.bind_batch((source_b, None, source_a), 0)
    assert transfer.ptrs[0, 0] == 2000
    assert transfer.ptrs[0, 8] == 1000
    selected = torch.tensor([[0, 12, 256, 273]] * capacity)
    slots = torch.arange(capacity * 4).reshape(capacity, 4)
    counts = torch.full((capacity, 16), 4, dtype=torch.int32)
    transfer.load(selected, counts, slots)
    assert len(calls) == 1
    sent = calls[-1]
    assert sent[1] is slots and sent[2] is selected and sent[3] is counts
    assert sent[4] is transfer.ptrs and sent[5] is transfer.valid_tokens
    assert sent[5].view(-1).tolist() == [273, 0, 13] + [0] * (capacity - 3)
    assert transfer.ptrs[1, 8] == 1000 + 13 * 512 * 4
    transfer.bind_batch((source_a, source_b), 0)
    assert transfer.valid_tokens[2:].eq(0).all()
    assert addresses == (transfer.ptrs.data_ptr(), transfer.valid_tokens.data_ptr())
    transfer.clear_source()
    transfer.load(selected, counts, slots)
    assert calls[-1][5].eq(0).all()


@pytest.mark.parametrize("capacity", [1, 4, 16])
def test_incremental_tables_match_full_binding_through_transitions(
    transfer_module, capacity
):
    import random

    module, _ = transfer_module
    full, delta = make_transfer(module, capacity), make_transfer(module, capacity)
    addresses = delta.ptrs.data_ptr(), delta.valid_tokens.data_ptr()
    rng = random.Random(918)
    previous, sources = None, []
    used_delta = False
    for step in range(100):
        if not sources or rng.random() < 0.25:
            sources = [None] * rng.randrange(capacity + 1)
        elif rng.random() < 0.3:
            rng.shuffle(sources)
        if sources:
            lane = rng.randrange(len(sources))
            count = rng.randrange(1, 5)
            sources[lane] = (
                None
                if rng.random() < 0.2
                else make_source(
                    [10000 * (step + 1) + i * 1000 for i in range(count)],
                    [256] * (count - 1) + [rng.randrange(1, 257)],
                )
            )
        full.bind_batch(sources, 0)
        lanes = (
            None
            if previous is None
            else tuple(
                i
                for i in range(max(len(previous), len(sources)))
                if (previous[i] if i < len(previous) else None)
                is not (sources[i] if i < len(sources) else None)
            )
        )
        selected = None if lanes is None else delta.plan_bind_update(sources, lanes)
        used_delta |= selected is not None
        delta.bind_batch(sources, 0, lanes=selected)
        torch.testing.assert_close(delta.ptrs, full.ptrs, rtol=0, atol=0)
        torch.testing.assert_close(
            delta.valid_tokens, full.valid_tokens, rtol=0, atol=0
        )
        assert addresses == (delta.ptrs.data_ptr(), delta.valid_tokens.data_ptr())
        previous = tuple(sources)
    assert used_delta


@pytest.mark.parametrize("lanes", [(-1,), (4,), (1, 1), ("0",)])
def test_bad_delta_lanes_fail_before_writing(transfer_module, lanes):
    module, _ = transfer_module
    transfer = make_transfer(module, 4)
    transfer.ptrs.fill_(77)
    transfer.valid_tokens.fill_(33)
    with pytest.raises(ValueError, match="lane"):
        transfer.bind_batch([], 0, lanes=lanes)
    assert torch.all(transfer.ptrs == 77) and torch.all(transfer.valid_tokens == 33)


def test_delta_plan_avoids_more_writes_and_preserves_unchanged_lanes(transfer_module):
    module, _ = transfer_module
    transfer = make_transfer(module, 4)
    sources = [make_source([1000 + i], [256]) for i in range(4)]
    transfer.bind_batch(sources, 0)
    old = transfer.ptrs.clone()
    sources[1] = make_source([9000, 10000], [256, 17])
    assert transfer.plan_bind_update(sources, (1,)) == (1,)
    assert transfer.plan_bind_update(sources, (0, 1, 2, 3)) is None
    transfer.bind_batch(sources, 0, lanes=(1,))
    assert torch.equal(old[:, :4], transfer.ptrs[:, :4])
    assert torch.equal(old[:, 8:], transfer.ptrs[:, 8:])
    sources[1] = None
    transfer.bind_batch(sources, 0, lanes=(1,))
    assert transfer.ptrs[:, 4:8].eq(0).all() and transfer.valid_tokens[1] == 0
    assert transfer.plan_bind_update(sources, ()) == ()


def test_delta_validates_all_affected_sources_before_clearing(transfer_module):
    module, _ = transfer_module
    transfer = make_transfer(module, 4)
    transfer.ptrs.fill_(77)
    with pytest.raises(ValueError, match="bounded chunk prefix"):
        transfer.bind_batch(
            [None, make_source([1000, 2000], [17, 256])], 0, lanes=(0, 1)
        )
    assert transfer.ptrs.eq(77).all()


def test_single_lane_update_reduces_table_write_dispatches(transfer_module):
    from collections import Counter
    from torch.utils._python_dispatch import TorchDispatchMode

    module, _ = transfer_module
    transfer = make_transfer(module, 16)
    sources = [
        make_source([1000 + i * 100 + j for j in range(4)], [256] * 4)
        for i in range(16)
    ]
    operations = Counter()

    class Writes(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if str(func) in {
                "aten.zero_.default",
                "aten.copy_.default",
                "aten.add.out",
                "aten.fill_.Scalar",
            }:
                operations[str(func)] += 1
            return func(*args, **(kwargs or {}))

    with Writes():
        transfer.bind_batch(sources, 0)
    assert sum(operations.values()) == 50
    sources[3] = make_source([9000, 10000, 11000, 12000], [256] * 4)
    lanes = transfer.plan_bind_update(sources, (3,))
    assert lanes == (3,)
    operations.clear()
    with Writes():
        transfer.bind_batch(sources, 0, lanes=lanes)
    assert sum(operations.values()) == 3
