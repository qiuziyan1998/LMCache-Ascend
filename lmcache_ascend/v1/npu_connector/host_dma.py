# SPDX-License-Identifier: Apache-2.0
"""CPU source tables, pinned packing arenas and final KV destinations for decode DMA."""

import os

import torch


def source_descriptor(source, layer_id, chunk_size, k_bytes, pe_bytes):
    key = (layer_id, chunk_size, k_bytes, pe_bytes)
    cache = source.host_dma_descriptors
    if cache is None:
        cache = {}
        object.__setattr__(source, "host_dma_descriptors", cache)
    if key in cache:
        return cache[key]
    logical = source.chunk_token_counts
    physical = source.physical_chunk_token_counts
    lengths = physical[layer_id] if physical else logical
    if (
        len(lengths) != len(logical)
        or any(
            not 0 < val <= cap <= chunk_size
            for val, cap in zip(logical, lengths, strict=True)
        )
        or any(n != chunk_size for n in logical[:-1])
        or not 0 < source.total_tokens <= sum(logical)
    ):
        raise ValueError("invalid host DMA logical or physical chunk extent")
    layer = source.layers[layer_id]
    if source.host_dma_pointer_loader is not None:
        if "compact_rows" not in cache:
            cache["compact_rows"] = source.host_dma_pointer_loader()
        starts = cache["compact_rows"][layer_id]
        if (
            starts.device.type != "cpu"
            or starts.dtype != torch.int64
            or starts.shape != (len(logical),)
        ):
            raise ValueError("invalid compact host pointer row")
    else:
        pointers = []
        chunks = layer.tensors or layer.memory_objs
        if len(chunks) != len(lengths):
            raise ValueError(
                "host DMA requires CPU chunk owners or compact manifest addresses"
            )
        for obj, cap in zip(chunks, lengths, strict=True):
            if isinstance(obj, torch.Tensor):
                if obj.device.type != "cpu" or not obj.is_contiguous():
                    raise ValueError("expected contiguous CPU KV chunk")
                ptr, size = obj.data_ptr(), obj.numel() * obj.element_size()
            elif hasattr(obj, "layer_data_ptr"):
                ptr, size = obj.layer_data_ptr(layer_id), obj.layer_size_bytes(layer_id)
            else:
                addr = obj.data_ptr
                ptr, size = addr() if callable(addr) else addr, obj.get_size()
            if not ptr or size < cap * (k_bytes + pe_bytes):
                raise ValueError("host KV packet is shorter than its physical extent")
            pointers.append(ptr)
        starts = torch.tensor(pointers, dtype=torch.int64, device="cpu")
    # The graph downloads the address of this small immutable CPU table. The
    # existing root completion lease keeps both the table and all KV pages live.
    table = torch.empty(2 + 2 * len(lengths), dtype=torch.int64, device="cpu")
    table[0], table[1] = source.total_tokens, chunk_size
    table[2::2] = starts
    table[3::2] = (
        starts + torch.tensor(lengths, dtype=torch.int64, device="cpu") * k_bytes
    )
    cache[key] = table
    return table


class HostDmaPool:
    """Reuse packing arenas across groups ordered on the worker's graph-side FIFO."""

    def __init__(self, pack_threads=4):
        if pack_threads < 1:
            raise ValueError("host DMA pack thread count must be positive")
        available = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count()
        )
        self.pack_threads = min(pack_threads, available or 1)
        # Typed DMA uses the same participation rule as an explicit thread count.
        self.size_adaptive = (
            "VLLM_ASCEND_SFA_HOST_PACK_THREADS" not in os.environ
            and os.getenv("VLLM_ASCEND_SFA_PREFETCH_TYPE") not in ("2", "3")
        )
        self.pack_team = None
        self.arenas = {}
        self.stream = None

    def clear(self):
        self.arenas.clear()
        self.stream = None
        self.pack_team = None

    def group(
        self, edges, width, *, diagnostics=False, single_thread_pack=False, direct=False
    ):
        from lmcache_ascend import c_ops

        if not hasattr(c_ops, "HostDmaArena"):
            raise RuntimeError(
                "rebuild LMCache-Ascend with CANN host functions and stream values"
            )
        if self.pack_threads > 1 and not single_thread_pack and self.pack_team is None:
            if not hasattr(c_ops, "HostDmaPackTeam"):
                raise RuntimeError(
                    "rebuild LMCache-Ascend to enable parallel host DMA packing"
                )
            self.pack_team = c_ops.HostDmaPackTeam(
                self.pack_threads, self.size_adaptive
            )
        k, pe = edges[0].destinations
        if self.stream is not None and self.stream != edges[0].stream:
            raise ValueError("host DMA staging must be ordered on one graph-side FIFO")
        self.stream = edges[0].stream
        device = k.device
        sizes = tuple(t.shape[2] * t.shape[3] * t.element_size() for t in (k, pe))
        lanes = edges[0].transfer.request_capacity
        if width <= 0 or any(n <= 0 or n % 32 for n in sizes):
            raise ValueError("invalid host DMA capture dimensions")
        for e in edges:
            planes = e.destinations
            if (
                len(planes) != 2
                or any(
                    t.device != device or t.ndim != 4 or not t.is_contiguous()
                    for t in planes
                )
                or planes[0].shape[:2] != planes[1].shape[:2]
                or tuple(t.shape[2] * t.shape[3] * t.element_size() for t in planes)
                != sizes
            ):
                raise ValueError(
                    "grouped host DMA requires matching packed K/PE row widths"
                )
            e.transfer.enable_host_dma()
        # Geometric capacities bound scratch across capture shapes. Groups
        # sharing a bucket consume one HBM arena, irrespective of model depth.
        capacity = 1 << (lanes - 1).bit_length()
        layer_capacity = len(edges) if direct else max(3, len(edges))
        key = (device, capacity, width, layer_capacity, sizes, direct)
        suitable = [
            key0
            for key0 in self.arenas
            if key0[0] == device
            and key0[2] == width
            and key0[4] == sizes
            and key0[5] == direct
            and key0[1] >= lanes
            and key0[3] >= len(edges)
        ]
        if suitable:
            key = min(suitable, key=lambda v: (v[1], v[3]))
        if key not in self.arenas:
            n = capacity * width
            header = ((n + 2) * 4 + 63) // 64 * 64
            stride = (header + n * sum(sizes) + 63) // 64 * 64
            stage = torch.empty(
                (layer_capacity, 0 if direct else stride),
                dtype=torch.uint8,
                device=device,
            )
            words = torch.empty(1, dtype=torch.int64, device=device)
            arena = c_ops.HostDmaArena(
                capacity, width, layer_capacity, *sizes, stage, words
            )
            self.arenas[key] = (stage, words, arena)
        team = None if single_thread_pack else self.pack_team
        return HostDmaGroup(
            self.arenas[key], edges, lanes, width, diagnostics, team, direct
        )


class HostDmaGroup:
    def __init__(self, storage, edges, lanes, width, diagnostics, team, direct=False):
        from lmcache_ascend import c_ops

        self.storage, self.lanes, self.width = storage, lanes, width
        self.direct = direct
        self.handles = [e.transfer.host_dma_lanes.data_ptr() for e in edges]
        args = (storage[2], lanes, width, len(edges), diagnostics)
        self.job = (
            c_ops.HostDmaJob(*args) if team is None else c_ops.HostDmaJob(*args, team)
        )
        if direct:
            self.job.set_destinations(
                [e.destinations[0] for e in edges], [e.destinations[1] for e in edges]
            )

    def begin(self, payload):
        ids, counts, slots = payload
        device = self.storage[0].device
        if (
            ids.shape != (self.lanes, self.width)
            or slots.shape != ids.shape
            or counts.numel() != self.lanes
            or ids.dtype not in (torch.int32, torch.int64)
            or slots.dtype not in (torch.int32, torch.int64)
            or counts.dtype != torch.int32
            or any(not t.is_contiguous() or t.device != device for t in payload)
        ):
            raise ValueError(
                "host DMA expects dense rank-local miss IDs, counts and device slots"
            )
        args = ids.data_ptr(), ids.element_size(), counts.data_ptr(), self.handles
        if self.direct:
            self.job.begin_direct(*args, slots.data_ptr(), slots.element_size())
        else:
            self.job.begin(*args)

    def begin_ring(self, payload, header):
        ids = payload[0]
        if (
            not self.direct
            or ids.shape != (self.lanes, self.width)
            or header.shape != (self.lanes, 16)
            or any(
                t.device != self.storage[0].device
                or t.dtype != torch.int32
                or not t.is_contiguous()
                for t in (ids, header)
            )
        ):
            raise ValueError("Invalid captured circular KV DMA payload")
        self.job.begin_ring(ids.data_ptr(), header.data_ptr(), self.handles)

    def complete_layer(self, index, edge):
        if self.direct:
            self.job.wait_layer(index)
        else:
            self.scatter(index, edge)

    def scatter(self, index, edge):
        self.job.scatter(
            index,
            edge.max_aiv_cores,
            self.storage[0][index],
            edge.payload[2],
            *edge.destinations,
        )
