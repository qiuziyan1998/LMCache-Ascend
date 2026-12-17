# SPDX-License-Identifier: Apache-2.0
"""Fixed-address, device-selected sparse MLA transfers for ACL graph replay."""

# Standard
from collections.abc import Sequence

# Third Party
import torch
from lmcache.v1.gpu_connector.sparse import PreparedSparseSource

# First Party
from lmcache_ascend.v1.kv_format import KVCacheFormat
from lmcache_ascend.v1.npu_connector.utils import (
    prepare_sparse_direct_destination_state,
    sparse_graph_kv_transfer,
)


def prepare_source_pointer_pairs(
    source: PreparedSparseSource, chunk_size: int, k_bytes: int
) -> None:
    """Prepare all layers on the producer stream; caller must fence publication."""
    if (
        source.graph_pointer_pairs is not None
        or source.validated_chunk_size != chunk_size
    ):
        return
    counts = source.chunk_token_counts
    if not counts:
        return
    try:
        pairs = torch.empty(
            (2, len(source.layers), len(counts)),
            dtype=torch.int64,
            device=source.pointer_device,
        )
    except torch.OutOfMemoryError:
        # Optional metadata only; no work was submitted and the existing
        # per-layer binding can use the original pointer rows without it.
        return
    # Attach before submission so a failed launch retains the allocation with
    # the source until the existing cold-load cleanup fences its stream.
    object.__setattr__(source, "graph_pointer_pairs", (k_bytes, pairs))
    torch.stack(tuple(layer.chunk_ptrs_npu for layer in source.layers), out=pairs[0])
    torch.add(pairs[0], chunk_size * k_bytes, out=pairs[1])
    physical = getattr(source, "physical_chunk_token_counts", ())
    if physical:
        tails = tuple(row[-1] for row in physical)
        if len(set(tails)) == 1:
            if tails[0] != chunk_size:
                pairs[1, :, -1].add_((tails[0] - chunk_size) * k_bytes)
        else:
            offsets = torch.tensor(
                [(tail - chunk_size) * k_bytes for tail in tails],
                dtype=torch.int64,
                device=source.pointer_device,
            )
            pairs[1, :, -1].add_(offsets)
    elif counts[-1] != chunk_size:
        pairs[1, :, -1].add_((counts[-1] - chunk_size) * k_bytes)


class SparseGraphTransfer:
    """One layer's stable source tables and process-owned destinations.

    ``bind`` is graph-external; ``load`` is captured on the compute stream.
    Source ownership is provided by LMCache's request lease, NOT this object.
    Callers must fence replay before finalizing or replacing that lease.

    One kernel copies K and PE using separate device pointer tables. Physical
    tail offsets and logical token limits can change without recapture. It also
    handles request lanes and masks invalid selections, with no torch where,
    index conversion or temporary payload tensors in the captured graph.
    """

    def __init__(
        self,
        kv_caches: tuple[torch.Tensor, torch.Tensor],
        slot_mapping: torch.Tensor,
        chunk_size: int,
        max_tokens: int,
        request_capacity: int = 1,
    ) -> None:
        if chunk_size <= 0 or max_tokens <= 0:
            raise ValueError("chunk_size and max_tokens must be positive")
        if len(kv_caches) != 2 or any(t.ndim != 4 for t in kv_caches):
            raise ValueError("Full graph requires unbundled paged K/PE caches")
        if any(t.dtype != kv_caches[0].dtype for t in kv_caches):
            raise ValueError("K and PE must have the same dtype")
        self.chunk_size = chunk_size
        self.max_tokens = max_tokens
        self.capacity = (max_tokens + chunk_size - 1) // chunk_size
        if (
            request_capacity <= 0
            or request_capacity * self.capacity * chunk_size >= 2**31
        ):
            raise ValueError("Graph request capacity exceeds int32 token addressing")
        self.request_capacity = request_capacity
        self.device = kv_caches[0].device
        self.k_bytes = (
            kv_caches[0].shape[-2]
            * kv_caches[0].shape[-1]
            * kv_caches[0].element_size()
        )
        self.ptrs = torch.zeros(
            (2, request_capacity * self.capacity), dtype=torch.int64, device=self.device
        )
        self.valid_tokens = torch.zeros(
            (request_capacity, 1), dtype=torch.int32, device=self.device
        )
        self.state = prepare_sparse_direct_destination_state(
            list(kv_caches), slot_mapping, KVCacheFormat.MLA_LATENT.value, 0, 0, 0
        )
        self.pe_bytes = (
            kv_caches[1].shape[-2]
            * kv_caches[1].shape[-1]
            * kv_caches[1].element_size()
        )
        self.host_dma_lanes = None
        # One transfer can belong to several captured keys at this capacity.
        self.device_source_read = False

    def enable_host_dma(self) -> None:
        """Called during graph preparation before binding live requests."""
        if self.host_dma_lanes is None:
            self.host_dma_lanes = torch.zeros(
                self.request_capacity, dtype=torch.int64, device=self.device
            )

    def bind(self, source: PreparedSparseSource, layer_id: int) -> None:
        """Upload request pointers before forward, without changing addresses."""
        if self.request_capacity != 1:
            raise ValueError("Use bind_batch for multiple request lanes")
        self.bind_batch((source,), layer_id)

    def validate_source(self, source: PreparedSparseSource, layer_id: int) -> None:
        counts = source.chunk_token_counts
        if (
            not counts
            or len(counts) > self.capacity
            or not 0 < source.total_tokens <= self.max_tokens
            or (
                getattr(source, "validated_chunk_size", None) != self.chunk_size
                and (
                    any(n != self.chunk_size for n in counts[:-1])
                    or not 0 < counts[-1] <= self.chunk_size
                    or sum(counts) < source.total_tokens
                )
            )
        ):
            raise ValueError(
                "Full graph source is not a contiguous bounded chunk prefix"
            )
        layer = source.layers[layer_id]
        if (
            layer.chunk_ptrs_npu.ndim != 1
            or layer.chunk_ptrs_npu.dtype != torch.int64
            or not layer.chunk_ptrs_npu.is_contiguous()
        ):
            raise ValueError("Source pointer table must be contiguous int64")
        if layer.chunk_ptrs_npu.numel() != len(counts):
            raise ValueError("Source pointer table and physical chunk lengths differ")
        if layer.chunk_ptrs_npu.device != self.device:
            raise ValueError("Source pointer table is on the wrong device")

    def plan_bind_update(
        self,
        sources: Sequence[PreparedSparseSource | None],
        changed_lanes: tuple[int, ...],
    ) -> tuple[int, ...] | None:
        """Choose fewer tensor writes; None preserves the full-bind path."""
        if not changed_lanes:
            return ()
        full_cost = 2  # Whole pointer and limit clears.
        lane_costs = []
        for source in sources:
            if source is None:
                lane_costs.append(2)
                continue
            counts = source.chunk_token_counts
            if not counts:
                return None  # Let normal validation report malformed geometry.
            pairs = getattr(source, "graph_pointer_pairs", None)
            writes = (
                2
                if pairs is not None and pairs[0] == self.k_bytes
                else 3 + int(counts[-1] != self.chunk_size)
            )
            full_cost += writes
            lane_costs.append(writes + int(len(counts) < self.capacity))
        cost = sum(lane_costs[i] if i < len(lane_costs) else 2 for i in changed_lanes)
        return changed_lanes if cost < full_cost else None

    def bind_batch(
        self,
        sources: Sequence[PreparedSparseSource | None],
        layer_id: int,
        *,
        lanes: tuple[int, ...] | None = None,
        bind_host_dma: bool = True,
        bind_limits: bool = True,
    ) -> None:
        """Bind ordered request lanes; None and padded lanes cannot transfer KV."""
        if len(sources) > self.request_capacity:
            raise ValueError("Graph sources exceed request capacity")
        if lanes is not None and (
            len(set(lanes)) != len(lanes)
            or any(
                not isinstance(i, int) or not 0 <= i < self.request_capacity
                for i in lanes
            )
        ):
            raise ValueError("Invalid or duplicate graph source lane")
        selected = range(len(sources)) if lanes is None else lanes
        host_lanes = self.host_dma_lanes if bind_host_dma else None
        host_tables = {}
        # Validate all affected lanes before overwriting this layer's state.
        for lane in selected:
            source = sources[lane] if lane < len(sources) else None
            if source is not None:
                self.validate_source(source, layer_id)
                if host_lanes is not None:
                    from lmcache_ascend.v1.npu_connector.host_dma import (
                        source_descriptor,
                    )

                    host_tables[lane] = source_descriptor(
                        source, layer_id, self.chunk_size, self.k_bytes, self.pe_bytes
                    )
        if lanes is None:
            self.ptrs.zero_()
            if bind_limits:
                self.valid_tokens.zero_()
            if host_lanes is not None:
                host_lanes.zero_()
        for lane in selected:
            source = sources[lane] if lane < len(sources) else None
            if host_lanes is not None:
                table = host_tables.get(lane)
                host_lanes[lane].fill_(
                    table.data_ptr() if table is not None else 0
                )
            if source is None:
                if lanes is not None:
                    self.ptrs[
                        :, lane * self.capacity : (lane + 1) * self.capacity
                    ].zero_()
                    if bind_limits:
                        self.valid_tokens[lane].zero_()
                continue
            counts = source.chunk_token_counts
            layer = source.layers[layer_id]
            start = lane * self.capacity
            end = start + len(counts)
            if lanes is not None and len(counts) < self.capacity:
                self.ptrs[:, end : start + self.capacity].zero_()
            pairs = getattr(source, "graph_pointer_pairs", None)
            if pairs is not None and pairs[0] == self.k_bytes:
                self.ptrs[:, start:end].copy_(pairs[1][:, layer_id, :])
                if bind_limits:
                    self.valid_tokens[lane].fill_(source.total_tokens)
                continue
            self.ptrs[0, start:end].copy_(layer.chunk_ptrs_npu)
            # Validation guarantees full physical chunks except possibly the tail.
            torch.add(
                layer.chunk_ptrs_npu,
                self.chunk_size * self.k_bytes,
                out=self.ptrs[1, start:end],
            )
            physical = getattr(source, "physical_chunk_token_counts", ())
            tail_capacity = physical[layer_id][-1] if physical else counts[-1]
            if tail_capacity != self.chunk_size:
                self.ptrs[1, end - 1 : end].add_(
                    (tail_capacity - self.chunk_size) * self.k_bytes
                )
            if bind_limits:
                self.valid_tokens[lane].fill_(source.total_tokens)

    def load(
        self,
        selected: torch.Tensor,
        counts: torch.Tensor,
        slots: torch.Tensor,
        *,
        max_aiv_cores: int = 0,
        pieces: int = 1,
        gate_word: torch.Tensor | None = None,
        admission=None,
        copy_plan: torch.Tensor | None = None,
    ) -> None:
        """Capture device top-k to K/PE copies without preprocessing the payload."""
        if (
            selected.shape[0] != self.request_capacity
            or slots.shape != selected.shape
            or counts.shape[0] != self.request_capacity
        ):
            raise ValueError("Graph payload does not match request capacity")
        self.device_source_read = True
        sparse_graph_kv_transfer(
            self.state,
            slots,
            selected,
            counts,
            self.ptrs,
            self.valid_tokens,
            self.chunk_size,
            **({"max_aiv_cores": max_aiv_cores} if max_aiv_cores else {}),
            **({"pieces": pieces} if pieces != 1 else {}),
            **({"gate_word": gate_word} if gate_word is not None else {}),
            **({"admission": admission} if admission is not None else {}),
            **({"copy_plan": copy_plan} if copy_plan is not None else {}),
        )

    def load_tp_shard(self, payload, tp, cores):
        """Send only the live TP slice to the all-gather input."""
        from lmcache_ascend import c_ops

        selected, counts, slots = payload
        self.device_source_read = True
        c_ops.sparse_graph_kv_transfer(
            self.state, slots, selected, counts, self.ptrs, self.valid_tokens,
            self.chunk_size, cores, tp.world, None, None, None,
            tp.send, tp.rank, tp.ready,
        )

    def allocate_copy_plan(self, pieces: int) -> torch.Tensor:
        # One prefix per request and four int32 fields per slice. The graph
        # owns this allocation until every consumer of its indexer has joined.
        return torch.empty(
            self.request_capacity + 4 * pieces, dtype=torch.int32, device=self.device
        )

    def publish_copy_plan(
        self,
        counts: torch.Tensor,
        dense_counts: torch.Tensor,
        plan: torch.Tensor,
        row_width: int,
        pieces: int,
        max_aiv_cores: int,
    ) -> None:
        from lmcache_ascend import c_ops

        self.device_source_read = True
        c_ops.publish_sparse_copy_plan(
            counts, dense_counts, self.valid_tokens, plan,
            row_width, pieces, max_aiv_cores,
        )

    def clear_source(self) -> None:
        """Disable transfers for no-offload steps without changing graph inputs."""
        self.valid_tokens.zero_()
        if self.host_dma_lanes is not None:
            self.host_dma_lanes.zero_()
