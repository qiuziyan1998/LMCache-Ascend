# SPDX-License-Identifier: Apache-2.0
"""CPU source tables, pinned packing arenas and final KV destinations for decode DMA."""

import os
from threading import Lock
import time

import numpy as np
import torch


_cache_init_lock = Lock()


def _descriptor_cache(source):
    cache = source.host_dma_descriptors
    if cache is None:
        with _cache_init_lock:
            cache = source.host_dma_descriptors
            if cache is None:
                cache = {}
                object.__setattr__(source, "host_dma_descriptors", cache)
    return cache


def _descriptor_words(source, layer_ids, chunk_sizes, k_bytes, pe_bytes, cache):
    """Build the native [total, chunk, K0, PE0, ...] ABI for all selected layers."""
    logical = np.asarray(source.chunk_token_counts, dtype=np.int64)
    physical = source.physical_chunk_token_counts
    lengths = logical
    if physical:
        rows = [physical[i] for i in layer_ids]
        # Compact page manifests commonly share the same immutable extent tuple.
        lengths = np.asarray(
            rows[0] if all(r is rows[0] for r in rows) else rows, dtype=np.int64
        )
    if (
        not logical.size
        or lengths.shape[-1] != logical.size
        or not 0 < source.total_tokens <= logical.sum()
        or (logical <= 0).any()
        or (logical[:-1] != chunk_sizes).any()
        or (logical > lengths).any()
        or (lengths > chunk_sizes).any()
    ):
        raise ValueError("invalid host DMA logical or physical chunk extent")
    words = np.empty((len(layer_ids), 2 + 2 * logical.size), dtype=np.int64)
    words[:, 0], words[:, 1] = source.total_tokens, chunk_sizes[:, 0]
    starts = words[:, 2::2]
    if source.host_dma_pointer_loader is not None:
        if "compact_rows" not in cache:
            cache.setdefault("compact_rows", source.host_dma_pointer_loader())
        pages = cache["compact_rows"]
        if (
            pages.device.type != "cpu"
            or pages.dtype != torch.int64
            or pages.ndim != 2
            or pages.shape[1] != logical.size
        ):
            raise ValueError("invalid compact host pointer row")
        starts[:] = pages.numpy()[layer_ids, :]
    else:
        extents = np.broadcast_to(lengths, starts.shape)
        for row, layer_id in enumerate(layer_ids):
            layer = source.layers[layer_id]
            chunks = layer.tensors or layer.memory_objs
            if len(chunks) != logical.size:
                raise ValueError(
                    "host DMA requires CPU chunk owners or compact manifest addresses"
                )
            row_bytes = int(k_bytes[row, 0] + pe_bytes[row, 0])
            for col, obj in enumerate(chunks):
                if isinstance(obj, torch.Tensor):
                    if obj.device.type != "cpu" or not obj.is_contiguous():
                        raise ValueError("expected contiguous CPU KV chunk")
                    ptr, size = obj.data_ptr(), obj.numel() * obj.element_size()
                elif hasattr(obj, "layer_data_ptr"):
                    ptr, size = (
                        obj.layer_data_ptr(layer_id),
                        obj.layer_size_bytes(layer_id),
                    )
                else:
                    addr = obj.data_ptr
                    ptr, size = addr() if callable(addr) else addr, obj.get_size()
                if not ptr or size < int(extents[row, col]) * row_bytes:
                    raise ValueError(
                        "host KV packet is shorter than its physical extent"
                    )
                starts[row, col] = ptr
    pe = words[:, 3::2]
    np.multiply(lengths, k_bytes, out=pe)
    np.add(starts, pe, out=pe)
    return words


def source_descriptor(source, layer_id, chunk_size, k_bytes, pe_bytes):
    # Standalone per-layer transfers retain their original tensor interface.
    key = (layer_id, chunk_size, k_bytes, pe_bytes)
    cache = _descriptor_cache(source)
    if key not in cache:
        geometry = np.asarray([[chunk_size, k_bytes, pe_bytes]], dtype=np.int64)
        words = _descriptor_words(
            source,
            (layer_id,),
            geometry[:, :1],
            geometry[:, 1:2],
            geometry[:, 2:],
            cache,
        )
        cache.setdefault(key, torch.from_numpy(words[0]))
    return cache[key]


class HostDmaSourceTable:
    """Publish one source snapshot for all captured jobs at a request capacity."""

    def __init__(self, capacity, entries, *, ring=False):
        self.capacity = capacity
        self.entries = entries
        self.layer_ids = tuple(i for i, _ in entries)
        layout = tuple((i, t.chunk_size, t.k_bytes, t.pe_bytes) for i, t in entries)
        self.cache_key = ("host_dma_source_rows", layout)
        geometry = np.asarray(layout, dtype=np.int64)
        self.chunk_sizes = geometry[:, 1:2]
        self.k_bytes = geometry[:, 2:3]
        self.pe_bytes = geometry[:, 3:4]
        self.row_offsets = np.arange(len(entries), dtype=np.int64)
        # Match the native metadata D2H buffer's 64-byte row alignment, even
        # when a graph captures fewer than eight request lanes.
        stride = (capacity + 7) // 8 * 8
        self.native = None
        self.shape = (len(entries), capacity if ring else stride)
        if ring:
            from lmcache_ascend import c_ops

            if not hasattr(c_ops, "HostDmaSourceTable"):
                raise RuntimeError(
                    "Rebuild LMCache-Ascend for circular KV host sources"
                )
            self.native = c_ops.HostDmaSourceTable(*self.shape)
            self.row_by_transfer = {id(t): row for row, (_, t) in enumerate(entries)}
            self.cache_key += (entries[0][1].device, entries[0][1].max_tokens)
            self.device_rows = None
        else:
            self.device_rows = torch.zeros(
                self.shape, dtype=torch.int64, device=entries[0][1].device
            )
            for row, (_, transfer) in zip(
                self.device_rows.unbind(), entries, strict=True
            ):
                transfer.host_dma_lanes = row[:capacity]
        self.last_upload = None

    def source_addresses(self, source) -> np.ndarray:
        """Return the source-owned CPU descriptor addresses for this graph layout."""
        cache = _descriptor_cache(source)
        result = cache.get(self.cache_key)
        if result is None:
            if self.native is not None:
                for layer, transfer in self.entries:
                    transfer.validate_source(source, layer)
            words = _descriptor_words(
                source,
                self.layer_ids,
                self.chunk_sizes,
                self.k_bytes,
                self.pe_bytes,
                cache,
            )
            addresses = words.ctypes.data + self.row_offsets * words.strides[0]
            # The graph lease retains the descriptors and their original KV pages.
            result = cache.setdefault(self.cache_key, (words, addresses))
        return result[1]

    def prepare_upload(self, sources, lanes=None):
        if len(sources) > self.capacity:
            raise ValueError("host DMA sources exceed the captured request capacity")
        full = lanes is None or self.last_upload is None
        if full:
            lanes = range(len(sources))
        updates = []
        for lane in lanes:
            if not 0 <= lane < self.capacity:
                raise ValueError("host DMA lane exceeds the captured request capacity")
            source = sources[lane] if lane < len(sources) else None
            addresses = 0 if source is None else self.source_addresses(source)
            updates.append((lane, addresses))
        # publish() copies into an immutable C++ snapshot before returning.
        # Only the device-table path needs fresh staging for an in-flight H2D.
        stage = self.last_upload if self.native is not None else None
        if stage is None:
            stage = torch.empty(
                self.shape,
                dtype=torch.int64,
                device="cpu",
                pin_memory=(
                    self.device_rows is not None
                    and self.device_rows.device.type != "cpu"
                ),
            )
        rows = stage.numpy()
        if full:
            rows.fill(0)
        elif self.native is None:
            np.copyto(rows, self.last_upload.numpy())
        for lane, addresses in updates:
            rows[:, lane] = addresses
        return stage

    def upload(self, stage):
        if self.native is None:
            self.device_rows.copy_(stage, non_blocking=True)
        else:
            self.native.publish(stage)
        self.last_upload = stage


class HostDmaTP:
    """One local TP communicator and one layer's workspace for all graphs."""

    def __init__(self, tp, lanes, width, k, pe, device):
        import tempfile

        from lmcache_ascend import c_ops

        if not hasattr(c_ops, "HostDmaTP"):
            raise RuntimeError(
                "Type 4 requires LMCache-Ascend built with HCCL config and AllGatherV"
            )
        native = c_ops.HostDmaTP
        self.rank, self.world = tp.rank_in_group, tp.world_size
        self.width, self.sizes, self.lanes = width, (k, pe), lanes
        size = native.mailbox_bytes(self.world, lanes, width)
        # Only live IDs and counts go here. KV itself never enters this file.
        # A double buffer lets a reader finish while the next group is arriving.
        file = None
        try:
            offer = None
            if self.rank == 0:
                file = tempfile.NamedTemporaryFile(dir="/dev/shm", prefix="sfa-tp-")
                file.truncate(size)
                offer = (file.name, native.root())
            path, root = tp.broadcast_object(offer, src=0)
            self.box = torch.from_file(
                path, shared=True, size=size, dtype=torch.uint8, device="cpu"
            )
            torch.distributed.barrier(group=tp.cpu_group)
        finally:
            if file is not None:
                file.close()
        # A rank can own a full request even when lanes < world size.
        packet_bytes = ((lanes + self.world - 1) // self.world) * width * (k + pe)
        self.packets = torch.zeros(
            (self.world + 1, packet_bytes), dtype=torch.uint8, device=device
        )
        self.send = self.packets[0]
        self.ready = torch.zeros(8, dtype=torch.int64, device=device)
        self.native = native(
            self.rank, self.world, lanes, width, k, pe, root,
            self.box, self.packets, self.ready,
        )


class HostDmaPool:
    """Reuse packing arenas across groups ordered on the worker's graph-side FIFO."""

    def __init__(self, pack_threads=4, *, ring=False, dma_streams=1):
        if pack_threads < 1:
            raise ValueError("host DMA pack thread count must be positive")
        if dma_streams not in (1, 2, 4, 8) or (dma_streams != 1 and not ring):
            raise ValueError("Only ring DMA supports multiple streams (1, 2, 4 or 8)")
        self.dma_streams = dma_streams
        self.tp = None
        available = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count()
        )
        self.pack_threads = min(pack_threads, available or 1)
        self.ring = ring
        # Typed DMA uses the same participation rule as an explicit thread count.
        self.size_adaptive = (
            "VLLM_ASCEND_SFA_HOST_PACK_THREADS" not in os.environ
            and os.getenv("VLLM_ASCEND_SFA_PREFETCH_TYPE") not in ("2", "3", "4")
        )
        self.pack_team = None
        self.pack_trace = None
        # Opt-in CPU-only timing for the two TP workers under comparison.
        if ring and (directory := os.getenv("LMCACHE_ASCEND_SFA_HOST_PACK_TRACE_DIR")):
            from lmcache_ascend import c_ops

            rank = 0
            if torch.distributed.is_initialized():
                from vllm.distributed import get_tensor_model_parallel_rank

                rank = get_tensor_model_parallel_rank()
            if rank in (0, 1):
                if not hasattr(c_ops, "HostDmaPackTrace"):
                    raise RuntimeError("Rebuild LMCache-Ascend to trace native CPU packing")
                os.makedirs(directory, exist_ok=True)
                filename = f"sfa-pack-tp{rank}-{os.getpid()}-{time.time_ns()}.bin"
                self.pack_trace = c_ops.HostDmaPackTrace(os.path.join(directory, filename))
        self.arenas = {}
        self.source_tables = {}
        self._ring_source_table = None
        self.stream = None

    def clear(self):
        self._ring_source_table = None
        self.arenas.clear()
        for table in self.source_tables.values():
            for _, transfer in table.entries:
                transfer.host_dma_lanes = None
        self.source_tables.clear()
        self.stream = None
        self.pack_team = None

    def enable_tp(self, tp, lanes, width, k, pe, device):
        if not self.ring or self.dma_streams != 1 or self.arenas or self.tp:
            raise ValueError("TP exchange needs a fresh ring pool with one DMA stream")
        self.tp = HostDmaTP(tp, lanes, width, k, pe, device)

    def register_sources(self, capacity, entries):
        table = self.source_tables.get(capacity)
        if table is None:
            table = HostDmaSourceTable(capacity, entries, ring=self.ring)
            if self.ring:
                if not self.source_tables:
                    self._ring_source_table = table
                elif (
                    self._ring_source_table is not None
                    and self._ring_source_table.cache_key != table.cache_key
                ):
                    # The producer has no batch shape yet. Bind shape-specific
                    # layouts once the runner selects the actual graph.
                    self._ring_source_table = None
            self.source_tables[capacity] = table
        elif len(table.entries) != len(entries) or any(
            old_layer != layer or old is not transfer
            for (old_layer, old), (layer, transfer) in zip(
                table.entries, entries, strict=True
            )
        ):
            raise RuntimeError("host DMA source rows changed after graph capture")

    def prepare_ring_source(self, source) -> None:
        """Build the source-owned CPU descriptors before the graph binds its lanes."""
        table = self._ring_source_table
        if table is not None:
            table.source_addresses(source)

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
        if self.tp is not None and (
            not direct or lanes > self.tp.lanes or self.tp.width != width
            or self.tp.sizes != sizes or self.tp.send.device != device
        ):
            raise ValueError("TP ring payload exceeds its startup allocation")
        table = self.source_tables.get(lanes)
        host_sources = table is not None and table.native is not None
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
            if not host_sources:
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
            # Native workers publish one 64-byte-aligned progress word per stream.
            streams = self.dma_streams
            if streams > 1 and not hasattr(c_ops.HostDmaArena, "stream_ids"):
                raise RuntimeError("Rebuild LMCache-Ascend for multi-stream ring DMA")
            words = torch.empty(1 if streams == 1 else 8 * streams, dtype=torch.int64, device=device)
            args = (capacity, width, layer_capacity, *sizes, stage, words)
            arena = c_ops.HostDmaArena(*args) if streams == 1 else c_ops.HostDmaArena(*args, streams)
            if self.tp is not None:
                arena.set_tp(self.tp.native)
            self.arenas[key] = (stage, words, arena)
        team = None if single_thread_pack else self.pack_team
        group = HostDmaGroup(
            self.arenas[key],
            edges,
            lanes,
            width,
            diagnostics,
            team,
            direct,
            table if host_sources else None,
        )
        group.tp = self.tp
        if self.pack_trace is not None:
            layer_ids = (
                [table.layer_ids[table.row_by_transfer[id(e.transfer)]] for e in edges]
                if host_sources
                else [-1] * len(edges)
            )
            group.job.set_pack_trace(self.pack_trace, layer_ids)
        return group


class HostDmaGroup:
    def __init__(
        self,
        storage,
        edges,
        lanes,
        width,
        diagnostics,
        team,
        direct=False,
        source_table=None,
    ):
        from lmcache_ascend import c_ops

        self.storage, self.lanes, self.width = storage, lanes, width
        self.direct = direct
        self.handles = (
            []
            if source_table is not None
            else [e.transfer.host_dma_lanes.data_ptr() for e in edges]
        )
        args = (storage[2], lanes, width, len(edges), diagnostics)
        self.job = (
            c_ops.HostDmaJob(*args) if team is None else c_ops.HostDmaJob(*args, team)
        )
        if source_table is not None:
            self.job.set_source_table(
                source_table.native,
                [source_table.row_by_transfer[id(e.transfer)] for e in edges],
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
