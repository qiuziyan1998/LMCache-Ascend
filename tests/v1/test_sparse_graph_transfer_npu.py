# SPDX-License-Identifier: Apache-2.0
"""Native ACL capture: real changing top-k, source pointers and partial tails.

Run from the repository root before loading the model:
python -m pytest --confcutdir=tests/v1 tests/v1/test_sparse_graph_transfer_npu.py
"""

import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("torch_npu")
pytestmark = pytest.mark.skipif(
    not torch.npu.is_available(), reason="requires an Ascend NPU"
)


@pytest.mark.parametrize("index", [torch.int32, torch.int64])
@pytest.mark.parametrize("slot", [torch.int32, torch.int64])
def test_prefetch_pieces_replay_registered_history(index, slot):
    test_one_capture_replays_live_topk_and_growing_cpu_history(
        16, (torch.bfloat16, index, slot, True), True, True, pieces=16
    )


@pytest.mark.parametrize("index", [torch.int32, torch.int64])
@pytest.mark.parametrize("slot", [torch.int32, torch.int64])
def test_moe_gate_replays_registered_history(index, slot):
    test_one_capture_replays_live_topk_and_growing_cpu_history(
        16, (torch.bfloat16, index, slot, True), True, True, pieces=8, moe_gate=True
    )


@pytest.mark.parametrize(
    "index,slot", [(torch.int32, torch.int64), (torch.int64, torch.int32)]
)
def test_host_dma_replays_changing_registered_sources(index, slot):
    test_one_capture_replays_live_topk_and_growing_cpu_history(
        4, (torch.bfloat16, index, slot, True), True, True, host_dma=True
    )


@pytest.mark.parametrize("tail", [13, 1024])
def test_prepared_pairs_multilayer_strided_bind(tail):
    """Real NPU table arithmetic/copies at 1M capacity, without reading KV payload."""
    from types import SimpleNamespace as NS
    from lmcache_ascend.v1.npu_connector.sparse_graph import (
        SparseGraphTransfer, prepare_source_pointer_pairs,
    )

    torch.npu.set_device(0)
    device = torch.device("npu:0")
    rows = torch.arange(79 * 1024, dtype=torch.int64, device=device).reshape(79, 1024) + 2**50
    source = NS(
        layers=tuple(NS(chunk_ptrs_npu=row) for row in rows.unbind(0)),
        chunk_token_counts=(1024,) * 1023 + (tail,),
        total_tokens=1023 * 1024 + tail, pointer_device=device,
        validated_chunk_size=1024, graph_pointer_pairs=None,
    )
    producer = torch.npu.Stream()
    producer.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(producer):
        prepare_source_pointer_pairs(source, 1024, 1024)
        ready = torch.npu.Event()
        ready.record()
    torch.npu.current_stream().wait_event(ready)
    transfer = SparseGraphTransfer(
        (torch.empty((2, 128, 1, 512), dtype=torch.bfloat16, device=device),
         torch.empty((2, 128, 1, 64), dtype=torch.bfloat16, device=device)),
        torch.zeros((2, 4), dtype=torch.int64, device=device), 1024, 1048576, 2,
    )
    for layer in (0, 77, 78):
        transfer.bind_batch((None, source), layer)
        expected = rows[layer].cpu()
        actual = transfer.ptrs[:, 1024:].cpu()
        torch.testing.assert_close(actual[0], expected, rtol=0, atol=0)
        offsets = torch.full((1024,), 1024 * 1024, dtype=torch.int64)
        offsets[-1] = tail * 1024
        torch.testing.assert_close(actual[1], expected + offsets, rtol=0, atol=0)
        assert transfer.valid_tokens[1].item() == source.total_tokens


@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize("prepared_pairs", [False, True])
@pytest.mark.parametrize("request_capacity", [1, 4, 16])
@pytest.mark.parametrize(
    "payload",
    [
        (torch.bfloat16, torch.int64, torch.int64, False),
        (torch.bfloat16, torch.int32, torch.int64, True),
        (torch.float16, torch.int64, torch.int32, True),
        (torch.float16, torch.int32, torch.int32, False),
    ],
)
def test_one_capture_replays_live_topk_and_growing_cpu_history(
    request_capacity, payload, incremental, prepared_pairs,
    pieces=1, moe_gate=False, host_dma=False
):
    from lmcache.v1.gpu_connector.sparse import (
        PreparedSparseSource,
        PreparedSparseSourceLayer,
    )
    from lmcache.v1.memory_management import PinMemoryAllocator
    from lmcache_ascend.v1.npu_connector.sparse_graph import SparseGraphTransfer, prepare_source_pointer_pairs

    helpers = Path(__file__).resolve().parents[2] / "benchmark/v1/kv_transfer"
    sys.path.insert(0, str(helpers))
    from load_benchmark_utils import (
        build_chunk_ptrs_npu,
        ensure_ascend_host_memory_registered,
    )

    ensure_ascend_host_memory_registered()
    device = torch.device("npu:0")
    # Isolated pytest runs skip conftest.py's NPU bootstrap. A device
    # descriptor alone does not create the context required by aclrtMallocHost.
    torch.npu.set_device(device)
    _ = torch.zeros(1, device=device)
    torch.npu.synchronize()
    dtype = torch.bfloat16
    k_width, pe_width, chunk_size = 512, 64, 256
    allocator = PinMemoryAllocator(64 * 1024 * 1024)
    dtype, selected_dtype, slot_dtype, count_matrix = payload
    owners = []

    def source_for(counts, offset, total=None):
        chunks = []
        for chunk_id, count in enumerate(counts):
            obj = allocator.allocate(torch.Size([count * (k_width + pe_width)]), dtype)
            assert obj is not None and obj.tensor is not None
            owners.append(obj)
            chunk = obj.tensor
            for i in range(count):
                token = chunk_id * chunk_size + i
                chunk[: count * k_width].view(count, k_width)[i].fill_(offset + token)
                chunk[count * k_width :].view(count, pe_width)[i].fill_(
                    offset + token + 100
                )
            chunks.append(chunk)
        source = PreparedSparseSource(
            layers=(
                PreparedSparseSourceLayer(
                    tuple(chunks), build_chunk_ptrs_npu(chunks, device)
                ),
            ),
            total_tokens=sum(counts) if total is None else total,
            chunk_token_counts=tuple(counts),
            pointer_device=device,
        )
        if prepared_pairs:
            object.__setattr__(source, "validated_chunk_size", chunk_size)
            load_stream = torch.npu.Stream()
            load_stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(load_stream):
                prepare_source_pointer_pairs(source, chunk_size, k_width * chunks[0].element_size())
                ready = torch.npu.Event()
                ready.record()
            torch.npu.current_stream().wait_event(ready)
        return source

    try:
        cases = [
            (source_for((256,), 1), [0, 17, 128, 255], 1),
            (source_for((256, 256), 1), [255, 256, 300, 511], 1),
            (source_for((256, 256, 17), 1), [0, 511, 512, 528], 1),
            (source_for((13,), 1000), [0, 3, 11, 12], 1000),
            # Logical history is shorter than the physical tail: the PE base
            # must still use 13, and selected tokens >= 10 must not be read.
            (source_for((13,), 100, total=10), [0, 9, 10, 12], 100),
        ]
        caches = tuple(
            torch.full(
                ((request_capacity * 4 + 15) // 16 + 1, 16, 1, width),
                -7,
                dtype=dtype,
                device=device,
            )
            for width in (k_width, pe_width)
        )
        slots = torch.arange(
            request_capacity * 4, dtype=slot_dtype, device=device
        ).view(request_capacity, 4)
        count_storage = torch.full(
            (request_capacity, 16), 99, dtype=torch.int32, device=device
        )
        count_storage[:, 0] = 4
        # Both [R,16] and a noncontiguous [R] column view are production layouts.
        counts = count_storage if count_matrix else count_storage[:, 0]
        scores = torch.zeros((request_capacity, 1024), device=device)
        transfer = SparseGraphTransfer(
            caches, slots, chunk_size, 1024, request_capacity=request_capacity
        )
        side = torch.npu.Stream() if pieces > 1 else None
        fork, done = torch.npu.Event(), torch.npu.Event()
        if moe_gate:
            from lmcache_ascend.c_ops import set_sparse_graph_prefetch_allowed

            gate_word = torch.empty(1, dtype=torch.int64, device=device)
            snapshot = tuple(torch.empty_like(cache) for cache in caches)
        else:
            gate_word = None

        if host_dma:
            from types import SimpleNamespace

            from lmcache_ascend.v1.npu_connector.host_dma import HostDmaPool

            side = torch.npu.Stream(device=device)
            fork, done = torch.npu.Event(), torch.npu.Event()
            dense = torch.empty(request_capacity, dtype=torch.int32, device=device)
            edge = SimpleNamespace(
                transfer=transfer, destinations=caches, max_aiv_cores=20, stream=side
            )
            pool = HostDmaPool()
            pool.register_sources(request_capacity, ((0, transfer),))
            dma = pool.group((edge,), 4)

        def bind(sources, lanes=None):
            if host_dma and lanes != ():
                table = pool.source_tables[request_capacity]
                table.upload(table.prepare_upload(sources, lanes))
            transfer.bind_batch(sources, 0, lanes=lanes, bind_host_dma=not host_dma)

        def load(selected):
            if host_dma:
                dense.copy_(count_storage[:, 0])
                edge.payload = (selected, dense, slots)
                main = torch.npu.current_stream()
                fork.record(main)
                with torch.npu.stream(side):
                    side.wait_event(fork)
                    dma.begin(edge.payload)
                    dma.scatter(0, edge)
                    done.record(side)
                main.wait_event(done)
                return
            if side is None:
                transfer.load(selected, counts, slots)
                return
            main = torch.npu.current_stream()
            # Force the entire copy to wait so the protected main-stream reads
            # see the original cache. After reopening, the join must expose new KV.
            if moe_gate:
                set_sparse_graph_prefetch_allowed(gate_word, False)
            fork.record(main)
            with torch.npu.stream(side):
                side.wait_event(fork)
                transfer.load(
                    selected, counts, slots, max_aiv_cores=12,
                    pieces=pieces, gate_word=gate_word,
                )
                done.record(side)
            if moe_gate:
                for before, cache in zip(snapshot, caches, strict=True):
                    before.copy_(cache)
                set_sparse_graph_prefetch_allowed(gate_word, True)
            main.wait_event(done)

        load(torch.topk(scores, 4).indices.to(selected_dtype))
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            selected = torch.topk(scores, 4).indices.to(selected_dtype)
            load(selected)
        addresses = (transfer.ptrs.data_ptr(), transfer.valid_tokens.data_ptr())
        previous = None
        lane_cases = [cases[0]] * request_capacity
        for step in range(len(cases)):
            if incremental:
                lane_cases[step % max(1, request_capacity - 1)] = cases[step]
            else:
                lane_cases = [
                    cases[(step + lane) % len(cases)]
                    for lane in range(request_capacity)
                ]
            sources = [case[0] for case in lane_cases]
            if request_capacity > 1:
                sources[-1] = None
            lanes = None
            if incremental and previous is not None:
                changed = tuple(
                    i
                    for i, (old, new) in enumerate(zip(previous, sources, strict=True))
                    if old is not new
                )
                lanes = transfer.plan_bind_update(sources, changed)
            bind(sources, lanes)
            previous = tuple(sources)
            scores.fill_(-1000)
            for lane, (_, tokens, _) in enumerate(lane_cases):
                for rank, token in enumerate(tokens):
                    scores[lane, token] = 10 - rank
            for cache in caches:
                cache.fill_(-7)
            if pieces > 1 or host_dma:
                live = [(step + row) % 5 for row in range(request_capacity)]
                count_storage[:, 0].copy_(torch.tensor(live, dtype=torch.int32, device=device))
            graph.replay()
            torch.npu.synchronize()
            if moe_gate:
                assert all(old.eq(-7).all().item() for old in snapshot)
            assert selected.cpu().tolist() == [case[1] for case in lane_cases]
            for plane, cache in enumerate(caches):
                flat = cache.view(-1, cache.shape[-1])
                for lane, (_, tokens, offset) in enumerate(lane_cases):
                    for column, token in enumerate(tokens):
                        slot = lane * 4 + column
                        value = (
                            -7
                            if sources[lane] is None
                            or ((pieces > 1 or host_dma) and column >= live[lane])
                            or token >= sources[lane].total_tokens
                            else offset + token + plane * 100
                        )
                        expected = torch.full_like(flat[slot], value)
                        torch.testing.assert_close(flat[slot], expected, rtol=0, atol=0)
                assert flat[request_capacity * 4 :].eq(-7).all().item()
            assert addresses == (
                transfer.ptrs.data_ptr(),
                transfer.valid_tokens.data_ptr(),
            )
        # Direct native execution also checks negative/huge selections and both
        # negative/too-large destination slots without accessing invalid memory.
        count_storage[:, 0].fill_(4)
        bind([cases[3][0]] * request_capacity)
        invalid = torch.tensor(
            [[0, 12, 13, -1]] * request_capacity, dtype=selected_dtype, device=device
        )
        def load_invalid():
            if host_dma:
                load(invalid)
            else:
                transfer.load(invalid, counts, slots)

        for cache in caches:
            cache.fill_(-7)
        slots.fill_(-1)
        load_invalid()
        slots.fill_(caches[0].shape[0] * 16)
        load_invalid()
        torch.npu.synchronize()
        assert all(cache.eq(-7).all().item() for cache in caches)
        slots.copy_(
            torch.arange(request_capacity * 4, dtype=slot_dtype, device=device).view_as(
                slots
            )
        )
        invalid[:, 2] = 2**40 if selected_dtype == torch.int64 else 2**30
        for active in (-1, 0, 1, 2, 4, 99):
            count_storage[:, 0] = active
            for cache in caches:
                cache.fill_(-7)
            load_invalid()
            torch.npu.synchronize()
            for plane, cache in enumerate(caches):
                flat = cache.view(-1, cache.shape[-1])
                for lane in range(request_capacity):
                    for column, value in enumerate((1000, 1012, -7, -7)):
                        expected = (
                            value + plane * 100 if column < min(2, active) else -7
                        )
                        torch.testing.assert_close(
                            flat[lane * 4 + column],
                            torch.full_like(flat[lane * 4 + column], expected),
                            rtol=0,
                            atol=0,
                        )
        # No-offload and zero-count steps must not read stale request pointers.
        for clear_source in (True, False):
            if clear_source:
                transfer.clear_source()
            else:
                bind([cases[0][0]] * request_capacity)
                counts.zero_()
            for cache in caches:
                cache.fill_(-7)
            graph.replay()
            torch.npu.synchronize()
            assert all(cache.eq(-7).all().item() for cache in caches)
    finally:
        torch.npu.synchronize()
        for obj in owners:
            obj.ref_count_down()


@pytest.mark.parametrize("world,rank", [(1, 0), (4, 0), (4, 3)])
@pytest.mark.parametrize("use_page_plan", [False, True])
def test_fused_prompt_prewarm_plane_and_slot_parity(world, rank, use_page_plan):
    """Exercise the real multilayer launch with registered host memory and fragmented HBM pages."""
    from types import SimpleNamespace as NS

    from lmcache.v1.memory_management import PinMemoryAllocator
    from lmcache_ascend.v1.npu_connector.prompt_prewarm import try_fused_prompt_prewarm

    helpers = Path(__file__).resolve().parents[2] / "benchmark/v1/kv_transfer"
    sys.path.insert(0, str(helpers))
    from load_benchmark_utils import (
        build_chunk_ptrs_npu,
        ensure_ascend_host_memory_registered,
    )

    ensure_ascend_host_memory_registered()
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.empty(1, device=device)
    chunk, page, tail = 256, 128, 101
    logical = (chunk, chunk, chunk, tail)
    total = sum(logical)
    positions = [
        p for p in range(total) if (p < page or p >= 288) and p // page % world == rank
    ]
    pages = [6, 1, 5, 0, 3, 2, 4]
    slots = [pages[i // page] * page + i % page for i in range(len(positions))]
    plan = None
    if use_page_plan:
        import numpy as np
        from vllm_ascend.distributed.kv_transfer.sparse_offload.resident_sorted_cache import (
            plan_fixed_prompt,
            publish_fixed_prompt,
        )

        plan = plan_fixed_prompt(total, total, page + total - 288, page, world, rank, np.asarray(pages), 4096)
        states = tuple(NS(generations=torch.full((2, 8), -1, dtype=torch.int64, device=device)) for _ in range(2))
    dtype = torch.bfloat16
    widths = (512, 64)
    layout = NS(
        prompt_prewarm_row_bytes=tuple(w * dtype.itemsize for w in widths),
        num_layers=3,
        kv_device=device,
    )
    connector = NS(_group_layouts={0: layout}, lmcache_chunk_size=chunk)
    allocator = PinMemoryAllocator(16 * 1024 * 1024)
    owners, caches, sources, expected, physical = [], [], [], [], []
    try:
        for layer in range(layout.num_layers):
            # The final K plane has a different physical stride in each layer.
            counts = (*logical[:-1], (chunk, tail, 133)[layer])
            physical.append(counts)
            chunks = []
            by_plane = [[], []]
            for chunk_id, count in enumerate(counts):
                obj = allocator.allocate(torch.Size([count * sum(widths)]), dtype)
                assert obj is not None and obj.tensor is not None
                owners.append(obj)
                data = obj.tensor.view(-1)
                for plane, plane_data in enumerate(
                    data.split([count * w for w in widths])
                ):
                    rows = plane_data.view(count, widths[plane])
                    # Mix layer, row, column, plane; all values are exact in BF16.
                    values = torch.arange(rows.numel()).view_as(rows)
                    rows.copy_((values + chunk_id * 37 + layer * 11 + plane * 3) % 241)
                    by_plane[plane].append(rows[: logical[chunk_id]])
                chunks.append(data)
            sources.append(NS(chunk_ptrs_npu=build_chunk_ptrs_npu(chunks, device)))
            pair = tuple(
                torch.full((len(pages), page, 1, w), -1, dtype=dtype, device=device)
                for w in widths
            )
            caches.append(pair)
            for plane, w in enumerate(widths):
                result = torch.full((len(pages) * page, w), -1, dtype=dtype)
                result[slots] = torch.cat(by_plane[plane])[positions]
                expected.append(result)

        source = NS(
            layers=sources,
            total_tokens=total,
            validated_chunk_size=chunk,
            chunk_token_counts=logical,
            physical_chunk_token_counts=physical,
            pointer_device=device,
            owner_lease=None,
        )
        assert try_fused_prompt_prewarm(
            connector, source, caches, () if use_page_plan else positions, () if use_page_plan else slots,
            fixed_plan=plan,
        )
        if use_page_plan:
            publish_fixed_prompt(states, 1, 17, plan.ranges)
            for state in states:
                assert state.generations.cpu().tolist() == [[-1] * 8, [-1, 17, *plan.ranges, -1]]
        for actual, reference in zip(
            (t for pair in caches for t in pair), expected, strict=True
        ):
            torch.testing.assert_close(
                actual.view_as(reference).cpu(), reference, rtol=0, atol=0
            )
    finally:
        torch.npu.synchronize()
        for obj in owners:
            obj.ref_count_down()
