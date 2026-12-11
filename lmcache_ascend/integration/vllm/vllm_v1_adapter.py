# SPDX-License-Identifier: Apache-2.0
# Standard
from collections.abc import Iterable, Mapping
from contextlib import closing
from dataclasses import dataclass, field
import logging
import os
import time
from typing import TYPE_CHECKING, Any, Optional

# Third Party
from lmcache.integration.vllm.vllm_v1_adapter import (
    LMCacheConnectorV1Impl,
    ReqMeta,
)
from lmcache.integration.vllm.preemption_checkpoint import CheckpointResult, CheckpointRestoreMiss
from lmcache.logging import init_logger
from lmcache.v1.cache_engine import LayerwiseStoreResult, LMCacheEngine
from lmcache.v1.prefill_admission import PrefillAdmissionBudget
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorRole,
    KVConnectorWorkerMetadata,
)
from vllm.distributed.parallel_state import get_tensor_model_parallel_rank
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.forward_context import is_forward_context_available
from vllm_ascend.live_source_handoff import (
    LIVE_SOURCE_EVENT_HANDOFF_KEY,
)
import numpy as np
import torch
from lmcache_ascend.v1.remote_fill_producer import parse_remote_fill_handoff

if TYPE_CHECKING:
    # Third Party
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)

_MOONCAKE_PREFERRED_SEGMENT_CONFIG = "lmcache.mooncake_preferred_segment"
_MOONCAKE_PREFERRED_KV_GROUP_CONFIG = "lmcache.mooncake_preferred_kv_group"
_REMOTE_FILL_ROUTING_KEYS = (
    "do_remote_decode",
    "do_remote_prefill",
    "last_token_id",
    "live_split_capabilities",
    "live_split_transfer_id",
    "num_prompt_blocks",
    "remote_block_ids",
    "remote_dcp_size",
    "remote_dp_rank",
    "remote_engine_id",
    "remote_host",
    "remote_multi_nodes_meta_mapping",
    "remote_pcp_size",
    "remote_port",
    "remote_ptp_size",
    "remote_request_id",
)
_REMOTE_FILL_PUBLIC_HANDOFF_KEYS = (
    "transfer_id",
    "request_attempt",
    "source_engine_id",
    "destination_engine_id",
    "destination_engine_epoch",
    "destination_dp_rank",
    "shared_cache_generation",
    "destination_tp_size",
    "destination_dp_size",
    "global_te_push",
    "token_hash_algorithm",
    "python_hash_seed",
)


def _remote_fill_response_params(
    params: Mapping[str, Any],
    terminal: Mapping[str, str | int],
    base: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Build the pointer-free producer response returned through vLLM."""

    result = dict(base or {})
    for key in _REMOTE_FILL_ROUTING_KEYS:
        if key in params:
            result[key] = params[key]
    raw_handoff = params.get("lmcache.remote_fill")
    public_handoff: dict[str, Any] = {}
    if isinstance(raw_handoff, Mapping):
        for key in _REMOTE_FILL_PUBLIC_HANDOFF_KEYS:
            if key in raw_handoff:
                public_handoff[key] = raw_handoff[key]
    public_handoff["terminal"] = dict(terminal)
    result["lmcache.remote_fill"] = public_handoff
    return result


def _remote_fill_handoff_qualified(request_configs: Any) -> bool:
    """Return whether this request may activate direct remote fill."""
    try:
        handoff = parse_remote_fill_handoff(request_configs)
    except ValueError:
        return False
    return bool(handoff is not None and handoff.global_te_push)


def _remote_fill_request_qualified(request: Any) -> bool:
    """Cache handoff qualification on one worker request metadata object."""

    cached = getattr(request, "_lmcache_remote_fill_qualified", None)
    if cached is None:
        cached = _remote_fill_handoff_qualified(request.request_configs)
        request._lmcache_remote_fill_qualified = cached
    return bool(cached)


def _persistent_direct_hbm_enabled(config: Any) -> bool:
    return config.dsa_group1_load_mode == "persistent_direct_hbm"


def _prepare_remote_fill_persistent_placement(
    request_configs: Any,
    *,
    group1_direct_hbm: bool = False,
) -> bool:
    """Select split-group Mooncake placement for qualified persistence."""

    if not _remote_fill_handoff_qualified(request_configs):
        return False
    assert isinstance(request_configs, dict)
    if group1_direct_hbm:
        segment = request_configs.get(_MOONCAKE_PREFERRED_SEGMENT_CONFIG)
        if not isinstance(segment, str) or not segment.strip():
            raise ValueError(
                "Group-1 direct HBM requires a decoder-local Mooncake segment"
            )
        request_configs[_MOONCAKE_PREFERRED_SEGMENT_CONFIG] = segment.strip()
        request_configs[_MOONCAKE_PREFERRED_KV_GROUP_CONFIG] = 1
    else:
        request_configs.pop(_MOONCAKE_PREFERRED_SEGMENT_CONFIG, None)
        request_configs.pop(_MOONCAKE_PREFERRED_KV_GROUP_CONFIG, None)
    return True


def _validate_remote_fill_sleep_mode(config: Any, vllm_config: Any) -> None:
    """Reject an allocator lifecycle that cannot yet drain armed writes."""

    if (
        getattr(config, "enable_remote_lmcache_store", False)
        and bool(
            getattr(
                getattr(vllm_config, "model_config", None),
                "enable_sleep_mode",
                False,
            )
        )
    ):
        raise ValueError(
            "direct remote LMCache store is incompatible with vLLM sleep mode "
            "until armed transfers can be drained before allocator changes"
        )


@dataclass
class LiveSourceWorkerMetadata(KVConnectorWorkerMetadata):
    descriptors: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    remote_fill_results: dict[str, dict[str, str | int]] = field(
        default_factory=dict
    )
    checkpoint_results = ()
    # Keyword-only to preserve CheckpointWorkerMetadata's positional protocol.
    prefill_admission: tuple[dict, ...] = field(default=(), kw_only=True)

    def aggregate(
        self, other: KVConnectorWorkerMetadata
    ) -> "LiveSourceWorkerMetadata":
        if not isinstance(other, LiveSourceWorkerMetadata):
            raise TypeError("Cannot aggregate incompatible LMCache worker metadata")
        merged = {req_id: list(items) for req_id, items in self.descriptors.items()}
        for req_id, items in other.descriptors.items():
            merged.setdefault(req_id, []).extend(items)
        results = dict(self.remote_fill_results)
        for req_id, result in other.remote_fill_results.items():
            existing = results.get(req_id)
            if existing is not None and existing != result:
                raise ValueError(
                    "Tensor-parallel ranks reported different remote-fill outcomes"
                )
            results[req_id] = dict(result)
        admission = self.prefill_admission + other.prefill_admission
        if self.checkpoint_results or other.checkpoint_results:
            return CheckpointWorkerMetadata(
                merged, results, self.checkpoint_results + other.checkpoint_results,
                prefill_admission=admission,
            )
        return LiveSourceWorkerMetadata(merged, results, prefill_admission=admission)


@dataclass
class CheckpointWorkerMetadata(LiveSourceWorkerMetadata):
    checkpoint_results: tuple[CheckpointResult, ...] = ()


@dataclass(slots=True)
class _LiveSourceReadyFence:
    event: Any
    event_source: str
    ready_at_finalize: Optional[bool]


class LMCacheAscendConnectorV1Impl(LMCacheConnectorV1Impl):
    supports_preemption_checkpoint = True

    def _engine_supports_omitted_prefix_tokens_all_modes(self) -> bool:
        return hasattr(LMCacheEngine, "_process_tokens_with_precomputed_hashes")

    def prewarm_prompt_tail(
        self, req_id: str, positions: tuple[int, ...] | memoryview = (), target_slots: tuple[int, ...] | memoryview = (),
        *, fixed_plan=None,
    ) -> bool:
        """Enqueue Group-0 rows from the published CPU source into physical HBM slots.

        The caller supplies a fixed page plan or explicit rank-local selections
        in global token coordinates. On success it can publish the resident mapping on
        the same stream. No layerwise decode iterator is advanced.
        """
        engine = self.lmcache_engine
        if (
            self.config.pd_role != "receiver"
            or not self._is_dsa_two_groups()
            or not engine.is_healthy()
        ):
            return False
        state = self._worker_retrieve_state.get(req_id)
        num_rows = len(positions) if fixed_plan is None else fixed_plan.num_rows
        if (
            state is None or not state.shared_request_active
            or state.dense_prefix_resident_tokens or not num_rows
        ):
            return False
        source = self._prepared_sparse_source(state, 0, state.token_count)
        if fixed_plan is None:
            source_end = positions[-1] + 1
            if positions[0] < 0:
                return False
        else:
            source_end = max(fixed_plan.ranges.head_end, fixed_plan.ranges.tail_end)
        if source is None or source_end > source.total_tokens:
            return False

        self._consume_dsa_cold_dense_load_readiness(state)
        caches = self._kvcaches_for_group(0)
        connector = engine.gpu_connector
        try:
            fused = False
            if self._fuse_fixed_prompt_prewarm:
                from lmcache_ascend.v1.npu_connector.prompt_prewarm import (
                    try_fused_prompt_prewarm,
                )

                fused = try_fused_prompt_prewarm(
                    connector, source, caches, positions, target_slots, fixed_plan=fixed_plan,
                )
            if not fused:
                if fixed_plan is not None:
                    positions, target_slots = fixed_plan.token_rows()
                selected = torch.as_tensor(np.asarray(positions, dtype=np.int32), device=self.device)
                slots = torch.as_tensor(np.asarray(target_slots, dtype=np.int64), device=self.device)
                transfer = connector.batched_to_gpu_head_token_wise(
                    prepared_sparse_source=source,
                    kvcaches=caches,
                    slot_mapping=slots,
                    kv_group=0,
                    registered_destination_layout=getattr(
                        self, "_sparse_destination_binding", None
                    ),
                )
                with closing(transfer):
                    next(transfer)
                    for _ in source.layers:
                        transfer.send((selected, 0, slots))
        finally:
            # Unleased CPU chunks may be unpinned when the request binding changes.
            if source.owner_lease is None:
                torch.npu.current_stream().synchronize()
        if logger.isEnabledFor(logging.INFO):
            cpu_dtype = engine._shared_cpu_dtype_for_kv_group(0)
            row_bytes = sum(connector.checkpoint_plane_widths(0)) * cpu_dtype.itemsize
            logger.info(
                "[PROMPT_TAIL_PREWARM] req_id=%s rank=%d rows=%d layers=%d h2d_bytes=%d mode=%s",
                req_id, engine.metadata.worker_id, num_rows, len(caches),
                num_rows * len(caches) * row_bytes, "fused" if fused else "layerwise",
            )
        return True

    def _record_dsa_cold_dense_load_readiness(
        self, state, readiness=None, additional_owners=()
    ):
        if (
            self._prepare_cold_graph_pointers
            and readiness is None
            and not state.dense_prefix_resident_tokens
        ):
            source = state.prepared_sparse_sources.get(0)
            caches = self._kvcaches_for_group(0)
            if (
                source is not None and caches
                and isinstance(caches[0], (tuple, list))
                and len(caches[0]) == 2 and caches[0][0].ndim == 4
            ):
                from lmcache_ascend.v1.npu_connector.sparse_graph import prepare_source_pointer_pairs

                key = caches[0][0]
                with torch.npu.stream(self.lmcache_engine.gpu_connector.load_stream):
                    prepare_source_pointer_pairs(
                        source, self._lmcache_chunk_size,
                        key.shape[-2] * key.shape[-1] * key.element_size(),
                    )
        return super()._record_dsa_cold_dense_load_readiness(
            state, readiness, additional_owners
        )

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        parent: KVConnectorBase_V1,
        kv_cache_config: Optional["KVCacheConfig"] = None,
    ):
        logger.debug("Initializing LMCacheAscendConnectorV1Impl")
        self._prepare_cold_graph_pointers = bool(
            int(os.getenv("VLLM_ASCEND_SFA_FULL_GRAPH", "0"))
        )
        self._fuse_fixed_prompt_prewarm = (
            int(os.getenv("VLLM_ASCEND_DSA_RESIDENT_PROMPT_TOKENS", "0")) > 0
            and os.getenv("LMCACHE_ASCEND_FUSED_PROMPT_PREWARM", "1") != "0"
        )
        self._defer_prepared_sparse_setup = self._prepare_cold_graph_pointers
        # Cache the existing dense-load compatibility switches on scheduler and
        # worker alike. Legacy staged copies cannot export async readiness.
        self._resident_cold_load_enabled = not any(
            os.getenv(name, "0").lower() in ("1", "true", "yes", "on")
            for name in (
                "LMCACHE_ASCEND_DENSE_DIRECT_DISABLE",
                "LMCACHE_ASCEND_DENSE_DIRECT_LOAD_DISABLE",
            )
        )
        super().__init__(
            vllm_config,
            role,
            parent,
            **(
                {"kv_cache_config": kv_cache_config}
                if kv_cache_config is not None
                else {}
            ),
        )
        if role == KVConnectorRole.WORKER and getattr(self, "_dsa_dcp_size", None):
            from vllm.distributed.parallel_state import get_tp_group
            from lmcache_ascend.v1.dcp_write_group import DcpWriteGroup

            self.lmcache_engine.dcp_write_group = DcpWriteGroup(
                get_tp_group(), float(self.config.blocking_timeout_secs),
            )
        checkpoint_worker = getattr(self.lmcache_engine, "checkpoint_worker", None)
        if checkpoint_worker is not None:
            checkpoint_worker.configure_capacity(self._decode_window_save_window_size, self._lmcache_chunk_size)
        # LMCache-NPU initializes this field only for worker connectors;
        # EngineCore also constructs this implementation for the scheduler.
        self.use_layerwise = bool(
            getattr(
                self,
                "use_layerwise",
                getattr(self.config, "use_layerwise", False),
            )
        )
        self.store_async = self.config.store_async
        self._prefill_admission_enabled = bool(
            self.use_layerwise and self._layerwise_prefill_p_node
        )
        self._prefill_admission = (
            PrefillAdmissionBudget(vllm_config.parallel_config.tensor_parallel_size)
            if self._prefill_admission_enabled and role == KVConnectorRole.SCHEDULER
            else None
        )
        self._prefill_admission_retired: set[str] = set()
        self._prefill_admission_last_report: Optional[dict] = None
        self._prefill_admission_report_time = 0.0
        self._prefill_admission_wait_logged: set[str] = set()
        self._force_layerwise_prefill_store = bool(
            self.use_layerwise
            and os.getenv("VLLM_ASCEND_LAYERWISE_PREFILL_P_NODE", "false")
            .strip()
            .lower() == "true"
        )
        get_extra = getattr(self.config, "get_extra_config_value", None)
        _validate_remote_fill_sleep_mode(self.config, vllm_config)
        self._remote_store_requested = bool(
            getattr(self.config, "enable_remote_lmcache_store", False)
            and getattr(self.config, "pd_role", None) != "receiver"
        )
        self._direct_store_requested = bool(
            self._remote_store_requested
            or (
                get_extra("mooncake_direct_npu_prefill_store", False)
                if callable(get_extra)
                else False
            )
        )
        # The provider must not self-activate the hybrid wire format.  A new
        # LMCache provider can be paired with an older vLLM/Mooncake consumer;
        # in that case an unnegotiated latent extension could discard the
        # otherwise valid group-1 source descriptor. AscendMultiConnector enables this
        # only after both sides of the in-process transport negotiate support.
        self._live_latent_split_requested = False
        self._direct_store_observed_layers: set[str] = set()
        self._direct_store_step_supported: Optional[bool] = None
        self._completed_layerwise_stores: dict[
            tuple[str, int], LayerwiseStoreResult
        ] = {}
        self._scheduler_live_sources: dict[str, list[dict[str, Any]]] = {}
        self._scheduler_remote_fill_results: dict[
            str, dict[str, str | int]
        ] = {}
        self._unfenced_live_stores: dict[str, ReqMeta] = {}
        self._latest_live_source_ready_event: Any = None
        self._latest_live_source_ready_event_source = "missing"
        self._latest_direct_source_ready_events: dict[str, Any] = {}
        self._live_source_ready_fences: dict[str, _LiveSourceReadyFence] = {}
        self._finalized_live_source_submissions: set[str] = set()

        if self._direct_store_requested and self._force_layerwise_prefill_store:
            logger.warning(
                "[PREFILL_STORE_FALLBACK] Layerwise prefill reuses %d KV banks; "
                "ignoring all-layer NPU direct-store/RemoteFill source reads. "
                "Using per-layer NPU-to-CPU saves before bank reuse and "
                "persistent remote publication. RemoteFill can send the "
                "completed CPU pages concurrently with Mooncake persistence.",
                self._layerwise_prefill_bank_count,
            )
        if self._direct_store_requested and not self._force_layerwise_prefill_store:
            extra = self.config.extra_config or {}
            valid = (
                self.store_async
                and self.config.store_async_max_queue_size == 2
                and str(self.config.remote_url).startswith("mooncakestore://")
                and self.use_layerwise
                and (
                    getattr(self, "_remote_store_requested", False)
                    or self.config.enable_shared_cpu_cache
                )
                and extra.get("mooncake_page_first_multi_buffer", False)
                and extra.get("mooncake_layer_merged_page_objects", False)
                and extra.get("save_only_first_rank", False)
                and extra.get("use_ascend_direct", False)
                and not extra.get("save_chunk_meta", False)
            )
            if not valid:
                raise ValueError(
                    "mooncake_direct_npu_prefill_store requires store_async=true, "
                    "store_async_max_queue_size=2, layerwise merged Mooncake pages, "
                    "save_only_first_rank, use_ascend_direct, and "
                    "save_chunk_meta=false"
                )
        if (
            role != KVConnectorRole.SCHEDULER
            and self.kv_role != "kv_consumer"
            and self.use_layerwise
            and self.store_async
            and not self._direct_store_requested
            and not self._force_layerwise_prefill_store
            and not getattr(self, "_dsa_dcp_size", None)
        ):
            raise ValueError(
                "Layerwise storing is not supported with async store"
            )
        logger.debug("store_async: %s", self.store_async)

    def configure_live_latent_source(self, enabled: bool) -> None:
        """Apply the two-sided hybrid-transport capability decision."""
        configure = getattr(super(), "configure_live_latent_source", None)
        if callable(configure):
            configure(enabled)
            return
        # Preserve startup compatibility with an older LMCache-NPU base.  It
        # has no hybrid transport hook, so fail closed without affecting the
        # established group-1 path.
        self._live_latent_split_requested = False

    def _producer_fence_handoff_targets(
        self,
        requests: Iterable[ReqMeta],
    ) -> tuple[tuple[str, int], ...]:
        mode = getattr(
            self.config, "remote_fill_submission_mode", "final_deferred"
        )
        return tuple(
            sorted({
                (request.req_id, len(request.token_ids))
                for request in requests
                if (
                    request.live_source_requested and request.is_last_prefill
                )
                or (
                    getattr(self, "_remote_store_requested", False)
                    and _remote_fill_request_qualified(request)
                    and (mode == "per_chunk" or request.is_last_prefill)
                )
            })
        )

    def _build_request_meta(
        self, tracker: Any, load_spec: Any, *, is_sparse_decode: bool = False,
    ) -> Optional[ReqMeta]:
        metadata = super()._build_request_meta(
            tracker, load_spec, is_sparse_decode=is_sparse_decode,
        )
        return metadata

    def start_load_kv(
        self,
        forward_context: ForwardContext,
        **kwargs: Any,
    ) -> None:
        """Start loads and arm a real producer-event handoff when required."""
        if getattr(self, "_force_layerwise_prefill_store", False):
            self.lmcache_engine.poll_layerwise_prefill_puts()
        if (
            getattr(self, "_force_layerwise_prefill_store", False)
            and self._remote_store_requested
            and forward_context.attn_metadata is not None
        ):
            # Do this before super() primes the storers and creates cache keys.
            # The direct callback is bypassed for banked P nodes, but the
            # Group-1 decoder-local Mooncake placement must not be bypassed.
            for request in self._parent._get_connector_metadata().requests:
                _prepare_remote_fill_persistent_placement(
                    request.request_configs,
                    group1_direct_hbm=_persistent_direct_hbm_enabled(self.config),
                )
        super().start_load_kv(forward_context, **kwargs)
        if forward_context.attn_metadata is None or not self.config.dsa_two_groups:
            return
        requests = self._direct_prefill_requests() or []
        targets = self._producer_fence_handoff_targets(requests)
        if not targets or not self._latent_layer_names:
            return
        existing = forward_context.additional_kwargs.setdefault(
            LIVE_SOURCE_EVENT_HANDOFF_KEY, targets
        )
        if existing != targets:
            forward_context.additional_kwargs.pop(
                LIVE_SOURCE_EVENT_HANDOFF_KEY, None
            )
            logger.warning(
                "Conflicting live-source event handoff; using persistent fallback"
            )

    def wait_for_save(self) -> None:
        """Seal timing events after all ordinary bank submissions, without a fence."""
        try:
            super().wait_for_save()
        finally:
            step_fb = getattr(self, "_step_recompute_fallback_req_ids", None)
            if isinstance(step_fb, set):
                step_fb.clear()

    def capture_live_source_event_handoff(
        self,
        forward_context: ForwardContext,
    ) -> bool:
        """Retain the published event across deferred MTP finalization."""

        arm = forward_context.additional_kwargs.pop(
            LIVE_SOURCE_EVENT_HANDOFF_KEY, None
        )
        if arm is None:
            return False
        requests = self._direct_prefill_requests() or ()
        targets = self._producer_fence_handoff_targets(requests)
        if arm != targets:
            return False
        attn_metadata = forward_context.attn_metadata
        # A single event cannot fence multiple DBO microbatch streams.
        if not isinstance(attn_metadata, Mapping):
            return False

        for producer_layer_name in reversed(self._latent_layer_names):
            source_ready_event = self._source_ready_event(
                producer_layer_name, attn_metadata
            )
            if source_ready_event is not None:
                break
        else:
            return False

        metadata = self._parent._get_connector_metadata()
        if getattr(metadata, "_live_source_event_handoff", None) is not None:
            delattr(metadata, "_live_source_event_handoff")
            logger.warning(
                "Duplicate live-source event handoff; using persistent fallback"
            )
            return False
        metadata._live_source_event_handoff = (  # type: ignore[attr-defined]
            targets,
            source_ready_event,
        )
        return True

    def _direct_prefill_requests(self) -> Optional[list[ReqMeta]]:
        # Receiver engines disable direct publication. Keep their local prefill
        # on the layerwise writer so both groups become a prepared CPU source.
        # Use the role on all TP ranks; passive sender engines are also disabled.
        if (
            getattr(self, "_force_layerwise_prefill_store", False)
            or not getattr(self, "_direct_store_requested", False)
            or getattr(self.config, "pd_role", None) == "receiver"
            or self.kv_role == "kv_consumer"
            or self.lmcache_engine is None
            or self._parent._connector_metadata is None
        ):
            return None
        metadata = self._parent._get_connector_metadata()
        requests = list(getattr(metadata, "requests", ()))
        if not requests or any(
            request.is_sparse_decode
            or request.is_decode_window_save
            or not request.slot_mapping
            or (
                self.config.dsa_two_groups
                and (
                    request.save_spec is None
                    or request.save_spec.can_save_indexer
                )
                and not request.indexer_slot_mapping
            )
            or (
                self.kv_role != "kv_producer"
                and not request.live_source_requested
                and (
                    request.save_spec is None
                    or not request.save_spec.can_save
                )
            )
            for request in requests
        ):
            return None
        return requests

    def _consume_completed_layerwise_store(
        self,
        request: ReqMeta,
        kv_group: int,
        completed: bool,
        result: Optional[LayerwiseStoreResult],
    ) -> None:
        super()._consume_completed_layerwise_store(
            request, kv_group, completed, result
        )
        if (
            (self._direct_store_requested or self._force_layerwise_prefill_store)
            and not getattr(self, "_dsa_dcp_size", None)
            and completed
            and result is not None
            and result.committed_end > 0
        ):
            self._completed_layerwise_stores[(request.req_id, kv_group)] = result

    def _abort_save_step(self, requests: Iterable[ReqMeta]) -> None:
        requests = tuple(requests)
        req_ids = {request.req_id for request in requests}
        try:
            super()._abort_save_step(requests)
        finally:
            if is_forward_context_available():
                get_forward_context().additional_kwargs.pop(
                    LIVE_SOURCE_EVENT_HANDOFF_KEY, None
                )
            metadata = getattr(self._parent, "_connector_metadata", None)
            if metadata is not None and hasattr(
                metadata, "_live_source_event_handoff"
            ):
                delattr(metadata, "_live_source_event_handoff")
            self._direct_store_step_supported = None
            self._direct_store_observed_layers.clear()
            self._latest_live_source_ready_event = None
            self._latest_live_source_ready_event_source = "missing"
            getattr(self, "_latest_direct_source_ready_events", {}).clear()
            for key in list(self._completed_layerwise_stores):
                if key[0] in req_ids:
                    self._completed_layerwise_stores.pop(key, None)
            if getattr(self, "_force_layerwise_prefill_store", False):
                self._forget_layerwise_store_results(req_ids)
            if self.lmcache_engine is not None:
                try:
                    self.lmcache_engine.wait_for_direct_stores(req_ids)
                except Exception:
                    logger.exception(
                        "Failed to drain direct stores while aborting %s",
                        sorted(req_ids),
                    )
                for req_id in req_ids:
                    self._unfenced_live_stores.pop(req_id, None)
                    fences = getattr(self, "_live_source_ready_fences", None)
                    if fences is not None:
                        fences.pop(req_id, None)
                    finalized = getattr(
                        self, "_finalized_live_source_submissions", None
                    )
                    if finalized is not None:
                        finalized.discard(req_id)
                self.lmcache_engine.drop_direct_store_states(req_ids)

    @staticmethod
    def _source_ready_event(layer_name: str, attn_metadata: Any) -> Any:
        metadata = attn_metadata
        if isinstance(attn_metadata, Mapping):
            metadata = attn_metadata.get(layer_name)
            if metadata is None and layer_name.endswith(".indexer.k_cache"):
                # SFA publishes one event after writing both the latent and
                # unbundled indexer caches, but ForwardContext stores it under
                # the latent attention-layer name.  Resolve the synthetic
                # indexer cache callback back to that unique sibling layer.
                sibling_metadata = [
                    value
                    for name, value in attn_metadata.items()
                    if isinstance(name, str)
                    and name.rsplit(".", 1)[0] + ".indexer.k_cache"
                    == layer_name
                ]
                if len(sibling_metadata) == 1:
                    metadata = sibling_metadata[0]
        return getattr(metadata, "reshape_cache_event", None)

    @staticmethod
    def _query_source_ready_event(event: Any) -> Optional[bool]:
        query = getattr(event, "query", None)
        if not callable(query):
            return None
        try:
            return bool(query())
        except Exception:
            logger.warning("Failed to query live-source NPU event", exc_info=True)
            return None

    def _fence_live_source_descriptors(self) -> None:
        fences = getattr(self, "_live_source_ready_fences", None)
        if not fences:
            return
        assert self.lmcache_engine is not None

        by_event: dict[int, tuple[Any, list[tuple[str, _LiveSourceReadyFence]]]] = {}
        for req_id, fence in fences.items():
            entry = by_event.setdefault(id(fence.event), (fence.event, []))
            entry[1].append((req_id, fence))

        completed: list[str] = []
        for event, requests in by_event.values():
            # This is an event-local producer fence.  It does not drain
            # unrelated NPU streams or invoke torch.npu.synchronize().
            event.synchronize()
            req_ids = [req_id for req_id, _ in requests]
            finalize_readiness = getattr(
                self.lmcache_engine, "finalize_live_source_readiness", None
            )
            if callable(finalize_readiness):
                finalize_readiness(req_ids)
            for req_id, fence in requests:
                completed.append(req_id)
        for req_id in completed:
            fences.pop(req_id, None)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        **kwargs: Any,
    ) -> None:
        """Use one direct page submission after all required layers are ready."""
        if getattr(self, "_dsa_dcp_size", None):
            # The cooperative writer joins all layers/ranks at wait_for_save.
            # DCP decoder caches have no rotating P banks to overwrite here.
            return
        requests = self._direct_prefill_requests()
        if requests is None:
            super().save_kv_layer(layer_name, kv_layer, attn_metadata, **kwargs)
            return
        if self._remote_store_requested:
            for request in requests:
                if _remote_fill_request_qualified(request):
                    _prepare_remote_fill_persistent_placement(
                        request.request_configs,
                        group1_direct_hbm=_persistent_direct_hbm_enabled(self.config),
                    )
        expected = set(self._latent_layer_names)
        if self.config.dsa_two_groups:
            expected.update(self._indexer_layer_names)
        if not expected:
            super().save_kv_layer(layer_name, kv_layer, attn_metadata, **kwargs)
            return
        if self._direct_store_step_supported is None:
            self._direct_store_step_supported = self._preflight_direct_store(
                requests
            )
        if not self._direct_store_step_supported:
            super().save_kv_layer(layer_name, kv_layer, attn_metadata, **kwargs)
            return
        if layer_name in expected:
            direct_ready_events = getattr(
                self, "_latest_direct_source_ready_events", None
            )
            if direct_ready_events is None:
                direct_ready_events = {}
                self._latest_direct_source_ready_events = direct_ready_events
            if layer_name in self._direct_store_observed_layers:
                self._direct_store_observed_layers.clear()
                self._latest_live_source_ready_event = None
                self._latest_live_source_ready_event_source = "missing"
                direct_ready_events.clear()
            self._direct_store_observed_layers.add(layer_name)
            source_ready_event = LMCacheAscendConnectorV1Impl._source_ready_event(
                layer_name, attn_metadata
            )
            if source_ready_event is not None:
                direct_ready_events[layer_name] = source_ready_event
                self._latest_live_source_ready_event = source_ready_event
                self._latest_live_source_ready_event_source = (
                    "attn_metadata.reshape_cache_event"
                )
        if not expected.issubset(self._direct_store_observed_layers):
            return

        retain_remote_fill_fence = bool(
            getattr(self, "_remote_store_requested", False)
            and any(_remote_fill_request_qualified(request) for request in requests)
        )
        complete_events = getattr(
            self, "_latest_direct_source_ready_events", {}
        )
        source_ready_events: tuple[Any, ...] = ()
        if expected.issubset(complete_events):
            unique_events: dict[int, Any] = {}
            for producer_event in complete_events.values():
                unique_events.setdefault(id(producer_event), producer_event)
            source_ready_events = tuple(unique_events.values())
        self._submit_direct_prefill_requests(
            requests,
            source_ready_event=self._latest_live_source_ready_event,
            source_ready_event_source=(
                self._latest_live_source_ready_event_source
            ),
            source_ready_events=source_ready_events,
        )
        if retain_remote_fill_fence:
            return
        self._direct_store_observed_layers.clear()
        self._latest_live_source_ready_event = None
        self._latest_live_source_ready_event_source = "missing"
        getattr(self, "_latest_direct_source_ready_events", {}).clear()

    def _direct_group_caches(self) -> dict[int, list]:
        self._refresh_kvcaches_list()
        groups = {0: self._kvcaches_for_group(0)}
        if self.config.dsa_two_groups:
            groups[1] = self._kvcaches_for_group(1)
        return {group: caches for group, caches in groups.items() if caches}

    def _direct_selected_groups(
        self, request: ReqMeta, group_caches: dict[int, list]
    ) -> dict[int, list]:
        selected = dict(group_caches)
        if (
            getattr(self, "_remote_store_requested", False)
            and _remote_fill_request_qualified(request)
        ):
            # Persistent SaveSpec flags describe which immutable pages still
            # need Mooncake puts.  The direct destination has an independent
            # LocalCPU prefix, so it needs both authoritative source groups;
            # the engine's persistent existence probe still suppresses
            # duplicate Mooncake writes.
            return selected
        save_spec = request.save_spec
        if save_spec is not None and self.config.dsa_two_groups:
            if not save_spec.can_save_latent:
                selected.pop(0, None)
            if not save_spec.can_save_indexer:
                selected.pop(1, None)
        return selected

    def _direct_request_inputs(
        self, request: ReqMeta, group_caches: dict[int, list]
    ) -> tuple[dict[int, list], dict[int, torch.Tensor], int]:
        mapping_base = int(getattr(request, "save_slot_mapping_base", 0) or 0)
        selected = self._direct_selected_groups(request, group_caches)
        slot_mappings = {
            group: self._windowed_sparse_save_mapping(request, group, mapping_base)
            for group in selected
        }
        if any(mapping is None for mapping in slot_mappings.values()):
            mapping_base = 0
            slot_mappings = {
                group: (
                    request.indexer_slot_mapping[0]
                    if group
                    else request.slot_mapping[0]
                )
                for group in selected
            }
        return selected, slot_mappings, mapping_base

    def _preflight_direct_store(self, requests: list[ReqMeta]) -> bool:
        assert self.lmcache_engine is not None
        group_caches = self._direct_group_caches()
        selected_groups = {
            group
            for request in requests
            for group in self._direct_selected_groups(request, group_caches)
        }
        selected = {
            group: group_caches[group] for group in sorted(selected_groups)
        }
        return not selected or self.lmcache_engine.direct_prefill_plan_supported(
            selected
        )

    def _submit_direct_prefill_requests(
        self,
        requests: list[ReqMeta],
        adopted_requests: Optional[set[str]] = None,
        *,
        finish_batch: bool = False,
        source_ready_event: Any = None,
        source_ready_event_source: str = "missing",
        source_ready_events: tuple[Any, ...] = (),
    ) -> None:
        """Submit direct pages; also used by the wait-for-save fallback."""
        if getattr(self, "_force_layerwise_prefill_store", False):
            # Neither a late callback nor finalization may expose banked NPU
            # addresses after subsequent layers have overwritten their data.
            return
        assert self.lmcache_engine is not None
        live_source_ready_fences = getattr(
            self, "_live_source_ready_fences", {}
        )
        finalized_live_sources = getattr(
            self, "_finalized_live_source_submissions", set()
        )
        sync_fb = getattr(self, "_sync_recompute_fallback_from_engine", None)
        if callable(sync_fb):
            sync_fb()
        kept_requests: list[ReqMeta] = []
        for request in requests:
            if self._is_fallback_req_id(request.req_id):
                self._cleanup_fallback_direct_requests((request.req_id,))
                continue
            if (
                request.req_id not in self._unfenced_live_stores
                and request.req_id not in live_source_ready_fences
                and request.req_id not in finalized_live_sources
            ):
                kept_requests.append(request)
        requests = kept_requests
        if not requests:
            return
        if not finish_batch and getattr(
            self, "_remote_store_requested", False
        ):
            # RemoteFill accepts readiness only from the exact post-forward
            # request/frontier handoff. Callback events remain retained until
            # _finish_save_batch submits this chunk.
            requests = [
                request
                for request in requests
                if not _remote_fill_request_qualified(request)
            ]
            if not requests:
                return
        group_caches = self._direct_group_caches()
        for request in requests:
            live_source = bool(getattr(request, "live_source_requested", False))
            selected, slot_mappings, mapping_base = self._direct_request_inputs(
                request, group_caches
            )
            live_selected = group_caches if live_source else selected
            if not selected and not live_selected:
                continue
            load_spec = getattr(request, "load_spec", None)
            committed_prefix = getattr(load_spec, "dsa_committed_end", None)
            if committed_prefix is None:
                committed_prefix = getattr(load_spec, "lmcache_cached_tokens", 0)
            verified_prefix_end = min(
                mapping_base,
                int(committed_prefix or 0),
            )
            live_token_ids = (
                getattr(request, "live_source_token_ids", None)
                if live_source
                and getattr(request, "live_source_token_ids", None)
                else request.token_ids
            )
            live_latent_mapping = getattr(
                request, "live_source_slot_mapping", None
            )
            live_indexer_mapping = getattr(
                request, "live_source_indexer_slot_mapping", None
            )
            live_slot_mappings = slot_mappings
            if live_source:
                live_slot_mappings = (
                    {
                        group: (
                            live_indexer_mapping[0]
                            if group
                            else live_latent_mapping[0]
                        )
                        for group in live_selected
                    }
                    if live_latent_mapping
                    and (
                        not self.config.dsa_two_groups
                        or live_indexer_mapping
                    )
                    else slot_mappings
                )
            parallel = self._vllm_config.parallel_config
            topology_supported = (
                int(getattr(parallel, "pipeline_parallel_size", 1)) == 1
                and int(getattr(parallel, "prefill_context_parallel_size", 1)) == 1
                and int(getattr(parallel, "decode_context_parallel_size", 1)) == 1
            )
            remote_fill_request = bool(
                self._remote_store_requested
                and _remote_fill_request_qualified(request)
            )
            if remote_fill_request:
                # Group 0 keeps the prefiller-local default. Direct-HBM Group 1
                # is prepositioned in the selected decoder's Mooncake segment.
                _prepare_remote_fill_persistent_placement(
                    request.request_configs,
                    group1_direct_hbm=_persistent_direct_hbm_enabled(self.config),
                )
                live_source = False
                self.lmcache_engine.discard_live_source_descriptor(request.req_id)
            if live_source and not topology_supported:
                logger.warning(
                    "Live split disabled for %s: PP/PCP/DCP must all equal 1",
                    request.req_id,
                )
                live_source = False
            if (
                live_source
                and request.is_last_prefill
                and source_ready_event is None
            ):
                # The descriptor exposes model-cache addresses to a remote
                # reader.  A current-stream event is not a valid substitute
                # for the attention producer's reshape_cache_event: Group 1
                # may have been restored or scattered on another stream.
                # Fail closed to the persistent path instead of publishing
                # bytes whose producer ordering is unknown.
                self.lmcache_engine.discard_live_source_descriptor(
                    request.req_id
                )
                logger.warning(
                    "Live split disabled for %s: final Group-1 source has "
                    "no producer NPU event",
                    request.req_id,
                )
                live_source = False
            if live_source:
                live_groups = (
                    (0, 1)
                    if getattr(self, "_live_latent_split_requested", False)
                    and get_tensor_model_parallel_rank() == 0
                    else (1,)
                )
                self.lmcache_engine.begin_live_source_descriptor(
                    request.req_id, live_groups
                )
                self.lmcache_engine.capture_live_source_step(
                    request.req_id,
                    live_token_ids,
                    live_selected,
                    live_slot_mappings,
                    request.request_configs,
                    0,
                    request.is_last_prefill,
                )
            else:
                live_groups = ()
            finalized_live = False
            if live_source and request.is_last_prefill:
                ready_at_finalize = None
                finalized_live = self.lmcache_engine.finalize_live_source_descriptor(
                    request.req_id,
                    len(live_token_ids),
                    get_tensor_model_parallel_rank(),
                    int(getattr(parallel, "data_parallel_index", 0) or 0),
                )
                if finalized_live:
                    finalized = getattr(
                        self, "_finalized_live_source_submissions", None
                    )
                    if finalized is None:
                        finalized = set()
                        self._finalized_live_source_submissions = finalized
                    finalized.add(request.req_id)
                if finalized_live and source_ready_event is not None:
                    fences = getattr(self, "_live_source_ready_fences", None)
                    if fences is None:
                        fences = {}
                        self._live_source_ready_fences = fences
                    fences[request.req_id] = _LiveSourceReadyFence(
                        event=source_ready_event,
                        event_source=source_ready_event_source,
                        ready_at_finalize=ready_at_finalize,
                    )
                elif finalized_live:
                    raise RuntimeError(
                        "Final live Group-1 descriptor has no producer NPU event"
                    )
            direct_store = self.lmcache_engine.direct_prefill_store_enabled()
            if direct_store and selected:
                direct_final = request.is_last_prefill
                if remote_fill_request:
                    # save_kv_layer can observe the last scheduler window before
                    # the request-matched forward-context handoff is adopted.
                    # Only _finish_save_batch owns that final causal boundary.
                    direct_final = direct_final and finish_batch
                pre_hashes = getattr(request, "prefill_chunk_hashes", None)
                pre_offsets = getattr(request, "prefill_chunk_offsets", None)
                self.lmcache_engine.store_direct_prefill(
                    request.req_id,
                    request.token_ids,
                    selected,
                    slot_mappings,
                    request.request_configs,
                    final=direct_final,
                    slot_mapping_base=mapping_base,
                    verified_prefix_end=verified_prefix_end,
                    # ReqMeta.token_ids is the scheduler-accepted store range
                    # after chunked-prefill and final-token policy.
                    accepted_store_end=len(request.token_ids),
                    source_ready_event=source_ready_event,
                    source_ready_event_source=source_ready_event_source,
                    source_ready_events=source_ready_events,
                    **(
                        {
                            "prefill_chunk_hashes": pre_hashes,
                            "prefill_chunk_offsets": pre_offsets,
                        }
                        if pre_hashes and pre_offsets
                        else {}
                    ),
                    prefix_slot_mappings=(
                        {
                            group: (
                                request.indexer_slot_mapping
                                if group else request.slot_mapping
                            )[0]
                            for group in selected
                        }
                        if remote_fill_request and verified_prefix_end > 0
                        and getattr(
                            self.config, "remote_fill_prefix_hole_repair", False
                        )
                        and not request.is_sparse_decode
                        and request.slot_mapping and request.indexer_slot_mapping
                        else None
                    ),
                )
            if (
                finalized_live
                and direct_store
                and selected
                and not direct_final
            ):
                self._unfenced_live_stores[request.req_id] = request

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> Optional[int]:
        budget = getattr(self, "_prefill_admission", None)
        if budget is not None and not request.request_id.startswith("mock_req"):
            allowed, error, details = budget.admit(
                request.request_id, request.num_tokens
            )
            if not allowed:
                if error:
                    request.kv_admission_error = error
                if (
                    details
                    and request.request_id not in self._prefill_admission_wait_logged
                ):
                    self._prefill_admission_wait_logged.add(request.request_id)
                return None
            if details:
                self._prefill_admission_wait_logged.discard(request.request_id)
        return super().get_num_new_matched_tokens(request, num_computed_tokens)

    def has_pending_control(self) -> bool:
        budget = getattr(self, "_prefill_admission", None)
        return bool(
            super().has_pending_control()
            or (
                budget is not None
                and (not budget.ready or budget.retiring or budget.waiting)
            )
        )

    def _build_prefill_admission_report(self) -> tuple[dict, ...]:
        """Publish allocator facts after worker cleanup, with no NPU operation."""
        if not getattr(self, "_prefill_admission_enabled", False):
            return ()
        now = time.monotonic()
        # Empty scheduler polls must not repeatedly scan a large CPU hot cache.
        retired = self._prefill_admission_retired
        previous = self._prefill_admission_last_report
        if (
            previous is not None
            and not retired
            and now - self._prefill_admission_report_time < 0.25
        ):
            return (dict(previous, retired=()),)
        unretired_sel_ids: frozenset[str] = frozenset()
        if retired:
            # This is the existing nonblocking readiness query, not a new
            # synchronization. Idle control steps must retire completed owners
            # even when there is no subsequent model batch to trigger cleanup.
            self._drain_dense_load_retirements()
            selected_src = getattr(self, "selected_kv_source", None)
            unretired_sel_fn = getattr(
                selected_src, "unretired_selected_request_ids", None
            )
            if callable(unretired_sel_fn):
                unretired_sel_ids = frozenset(unretired_sel_fn())
        engine = self.lmcache_engine
        metadata = engine.metadata
        rank = metadata.worker_id
        shared = self.config.get_extra_config_value(
            "enable_shared_cpu_cache", self.config.enable_shared_cpu_cache
        )
        owns_pool = not shared or metadata.is_first_rank()
        pool = None
        page_bytes = 0
        if owns_pool:
            backend = engine.storage_manager.local_cpu_backend
            if backend is None:
                raise RuntimeError(
                    "Layerwise prefill admission requires LocalCPUBackend"
                )
            pool = backend.get_prefill_admission_capacity()
            if "page_bytes" in pool:
                page_bytes = pool["page_bytes"]
            else:
                # Include alignment for the ordinary per-layer allocation fallback,
                # not only the smaller alignment overhead of merged pages.
                allocator = backend.get_memory_allocator()
                alignment = int(getattr(allocator, "align_bytes", 4096))
                shapes, dtypes = metadata.get_shapes(), metadata.get_dtypes()
                layer_counts = metadata.runtime_kv_group_layer_counts
                if layer_counts is None:
                    raise RuntimeError(
                        "Layerwise prefill admission requires resolved KV groups"
                    )
                page_bytes = sum(
                    int(shape.numel()) * dtype.itemsize + alignment * layers
                    for shape, dtype, layers in zip(
                        shapes, dtypes, layer_counts, strict=True
                    )
                )
        coordinator = getattr(self, "_cold_load_coordinator", None)
        pending = {
            state.req_id
            for state in (getattr(coordinator, "retirements", None) or {}).values()
        } | unretired_sel_ids
        completed = tuple(sorted(retired - pending))
        retired.difference_update(completed)
        report = dict(
            rank=rank,
            pool=pool,
            page_bytes=page_bytes,
            chunk_tokens=metadata.chunk_size,
            max_batch_tokens=self._vllm_config.scheduler_config.max_num_batched_tokens,
            retired=completed,
        )
        self._prefill_admission_last_report = report
        self._prefill_admission_report_time = now
        return (report,)

    def build_connector_worker_meta(self) -> Optional[KVConnectorWorkerMetadata]:
        if self.lmcache_engine is None:
            return None
        self._fence_live_source_descriptors()
        descriptors = self.lmcache_engine.drain_live_source_descriptors()
        remote_fill_results = (
            self.lmcache_engine.drain_remote_fill_terminal_results()
        )
        admission = self._build_prefill_admission_report()
        return (
            LiveSourceWorkerMetadata(
                {req_id: [descriptor] for req_id, descriptor in descriptors.items()},
                remote_fill_results,
                prefill_admission=admission,
            )
            if descriptors or remote_fill_results or admission
            else None
        )

    def update_connector_output(self, connector_output: Any) -> None:
        super().update_connector_output(connector_output)

    def update_connector_worker_metadata(
        self, metadata: KVConnectorWorkerMetadata, active_req_ids: set[str]
    ) -> None:
        if isinstance(metadata, LiveSourceWorkerMetadata):
            budget = getattr(self, "_prefill_admission", None)
            if budget is not None:
                budget.update(metadata.prefill_admission)
            for result in metadata.checkpoint_results:
                self.accept_preemption_result(result)
            for req_id, descriptors in metadata.descriptors.items():
                tracked = req_id in self._unfinished_requests
                # The final prefiller token may set the request status to
                # finished before this worker metadata is consumed.  The
                # scheduler still calls request_finished() later in the same
                # output-processing pass, and _unfinished_requests remains the
                # authoritative LMCache lifetime fence until then. Dropping a
                # descriptor solely because active is false loses the live
                # split offer; supported topologies then fall back to the
                # ordinary persistent-transfer path.
                if not tracked:
                    continue
                self._scheduler_live_sources[req_id] = list(descriptors)
            for req_id, result in metadata.remote_fill_results.items():
                if req_id in self._unfinished_requests:
                    results = getattr(
                        self, "_scheduler_remote_fill_results", None
                    )
                    if results is None:
                        results = {}
                        self._scheduler_remote_fill_results = results
                    results[req_id] = dict(result)

    def update_state_after_alloc(
        self, request: "Request", num_external_tokens: int, blocks: Any = None
    ) -> None:
        if request.request_id not in self._unfinished_requests:
            self._scheduler_live_sources.pop(request.request_id, None)
            getattr(self, "_scheduler_remote_fill_results", {}).pop(
                request.request_id, None
            )
        super().update_state_after_alloc(request, num_external_tokens, blocks)

    def _effective_skip_leading_tokens(
        self,
        _request: ReqMeta,
        save_spec: Any,
    ) -> int:
        # Ascend chunked prefill must not use producer transfer progress here.
        return save_spec.skip_leading_tokens

    def _prepare_direct_store_inputs(
        self,
        _request: ReqMeta,
        slot_mapping: torch.Tensor,
        save_context: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        assert self.lmcache_engine is not None
        ordering_event = save_context.get("ordering_event")
        if ordering_event is None:
            ordering_event = torch.npu.Event()
            ordering_event.record()
            save_context["ordering_event"] = ordering_event

        if slot_mapping.device.type == "npu":
            slot_mapping_npu = slot_mapping.to(dtype=torch.long)
        else:
            slot_mapping = slot_mapping.pin_memory()
            with torch.npu.stream(
                self.lmcache_engine.gpu_connector.store_stream
            ):
                slot_mapping_npu = slot_mapping.to(
                    device="npu",
                    dtype=torch.long,
                    non_blocking=True,
                )
        return slot_mapping, {
            "ordering_event": ordering_event,
            "slot_mapping_npu": slot_mapping_npu,
        }

    def _is_fallback_req_id(self, req_id: str) -> bool:
        is_fb = getattr(self, "_is_recompute_fallback_request", None)
        if callable(is_fb):
            return bool(is_fb(req_id))
        return req_id in (
            getattr(self, "_step_recompute_fallback_req_ids", None) or ()
        ) or req_id in (
            getattr(self.lmcache_engine, "_recompute_fallback_req_ids", None)
            or ()
        )

    def _cleanup_fallback_direct_requests(
        self, req_ids: Iterable[str]
    ) -> None:
        fb_tuple = tuple(dict.fromkeys(req_ids))
        if not fb_tuple:
            return
        unfenced = getattr(self, "_unfenced_live_stores", None)
        ready_fences = getattr(self, "_live_source_ready_fences", None)
        finalized_live = getattr(
            self, "_finalized_live_source_submissions", None
        )
        for fb_id in fb_tuple:
            if isinstance(unfenced, dict):
                unfenced.pop(fb_id, None)
            if isinstance(ready_fences, dict):
                ready_fences.pop(fb_id, None)
            if isinstance(finalized_live, set):
                finalized_live.discard(fb_id)
        self._forget_layerwise_store_results(fb_tuple)
        eng = self.lmcache_engine
        if eng is None:
            return
        discard_live = getattr(eng, "discard_live_source_descriptor", None)
        if callable(discard_live):
            for fb_id in fb_tuple:
                discard_live(fb_id)
        direct_states = getattr(eng, "_direct_store_states", None)
        pending_reqs = getattr(eng, "_pending_store_reqs", None)
        inflight_fb = tuple(
            fb_id
            for fb_id in fb_tuple
            if (
                isinstance(direct_states, dict)
                and (st := direct_states.get(fb_id)) is not None
                and (
                    bool(getattr(st, "futures", None))
                    or bool(getattr(st, "pending_keys", None))
                    or getattr(st, "remote_fill", None) is not None
                )
            )
            or (isinstance(pending_reqs, dict) and fb_id in pending_reqs)
        )
        if inflight_fb:
            wait_pending = getattr(eng, "wait_for_pending_stores", None)
            if callable(wait_pending):
                wait_pending(inflight_fb)
            else:
                wait_direct = getattr(eng, "wait_for_direct_stores", None)
                if callable(wait_direct):
                    wait_direct(set(inflight_fb))
        drop_direct = getattr(eng, "drop_direct_store_states", None)
        if callable(drop_direct):
            drop_direct(fb_tuple)

    def _finish_layerwise_prefill_batch(self) -> None:
        """Fence persistent saves without revisiting the reused NPU banks."""
        if self.kv_role == "kv_consumer" or self.lmcache_engine is None:
            return
        sync_fb = getattr(self, "_sync_recompute_fallback_from_engine", None)
        if callable(sync_fb):
            sync_fb()
        is_fb = getattr(self, "_is_fallback_req_id", None)
        metadata = self._parent._get_connector_metadata()
        fallback_req_ids = (
            {
                request.req_id
                for request in metadata.requests
                if is_fb(request.req_id)
            }
            if callable(is_fb)
            else set()
        )
        active_requests = tuple(
            request
            for request in metadata.requests
            if request.req_id not in fallback_req_ids
        )
        final_requests = tuple(
            request
            for request in active_requests
            if request.is_last_prefill and not request.is_sparse_decode
        )
        def _fill_metadata_cache(req):
            state = self._worker_retrieve_state.get(req.req_id)
            if state is not None and state.prefill_metadata_cache is not None:
                return self._prefill_metadata_cache_for_request(req, state)
            pre_hashes = getattr(req, "prefill_chunk_hashes", None)
            pre_offsets = getattr(req, "prefill_chunk_offsets", None)
            token_db = getattr(self.lmcache_engine, "token_database", None)
            if pre_hashes and pre_offsets and token_db is not None:
                from lmcache.v1.prefill_metadata import PrefillMetadataCache

                cache = PrefillMetadataCache()
                cache.seed_precomputed_hashes(
                    token_db,
                    pre_hashes,
                    pre_offsets,
                    request_configs=req.request_configs,
                )
                return cache
            return None

        batch_ok = False
        try:
            # Both groups' CPU pages now exist. Start the independent D-cache
            # fill BEFORE waiting for Mooncake puts, not after that barrier.
            self.lmcache_engine.submit_layerwise_prefill_fills(
                (request.req_id for request in active_requests),
                request_metadata=(
                    (
                        request.req_id,
                        request.token_ids,
                        request.request_configs,
                        lambda request=request: _fill_metadata_cache(request),
                    )
                    for request in active_requests
                    if not request.is_sparse_decode
                ),
            )
            self.lmcache_engine.poll_layerwise_prefill_puts(
                final=bool(final_requests),
                req_ids=tuple(request.req_id for request in final_requests),
            )
            # Only legacy/non-page fallback puts land in this set. Normal
            # Mooncake CPU-page puts use the bounded asynchronous queue above.
            self.lmcache_engine.wait_for_pending_sync_stores()
            batch_ok = True
        finally:
            completed = getattr(self, "_completed_layerwise_stores", {})
            self._completed_layerwise_stores = {}
            prev_pending = getattr(self, "_layerwise_local_store_results", None)
            if isinstance(prev_pending, dict) and prev_pending:
                for key, res in completed.items():
                    old_res = prev_pending.get(key)
                    old_unv = int(
                        getattr(old_res, "unverified_prefix_end", 0) or 0
                    )
                    if old_unv > int(
                        getattr(res, "unverified_prefix_end", 0) or 0
                    ):
                        setattr(res, "unverified_prefix_end", old_unv)
            pending = getattr(self, "_layerwise_local_store_results", None)
            if pending is None:
                pending = self._layerwise_local_store_results = {}
            pending.update(completed)
            if callable(is_fb):
                fallback_req_ids.update(
                    req_id for (req_id, _) in completed if is_fb(req_id)
                )
            if fallback_req_ids:
                fb_tuple = tuple(sorted(fallback_req_ids))
                poll_puts = getattr(
                    self.lmcache_engine, "poll_layerwise_prefill_puts", None
                )
                try:
                    if callable(poll_puts):
                        poll_puts(final=True, req_ids=fb_tuple)
                except Exception:
                    if batch_ok:
                        raise
                finally:
                    fill_srcs = getattr(
                        self.lmcache_engine,
                        "_layerwise_cpu_fill_sources",
                        None,
                    )
                    rel_pages = getattr(
                        self.lmcache_engine,
                        "release_layerwise_prefill_pages",
                        None,
                    )
                    for fb_id in fb_tuple:
                        for grp in (0, 1):
                            pending.pop((fb_id, grp), None)
                        if isinstance(fill_srcs, dict):
                            groups = fill_srcs.pop(fb_id, None)
                            if isinstance(groups, dict):
                                for entry in groups.values():
                                    if (
                                        isinstance(entry, tuple)
                                        and len(entry) >= 2
                                        and hasattr(entry[1], "release")
                                    ):
                                        entry[1].release()
                    cleanup_fb = getattr(
                        self, "_cleanup_fallback_direct_requests", None
                    )
                    if callable(cleanup_fb):
                        cleanup_fb(fb_tuple)
                    if callable(rel_pages):
                        for fb_id in fb_tuple:
                            rel_pages(fb_id)
        if not final_requests:
            return
        # Local completion is deliberately NOT adopted as persistent progress
        # until its remote barrier (including reused-prefix dependencies)
        # succeeds. Other requests may still have remote puts in flight.
        for request in final_requests:
            for group in (0, 1):
                result = pending.pop((request.req_id, group), None)
                if result is not None:
                    self.lmcache_engine.adopt_completed_layerwise_store(result)
            pre_hashes = getattr(request, "prefill_chunk_hashes", None)
            pre_offsets = getattr(request, "prefill_chunk_offsets", None)
            self.lmcache_engine.finish_layerwise_prefill_store(
                request.req_id,
                request.request_configs,
                required_store_end=len(request.token_ids),
                persistence_fenced=True,
                tokens=request.token_ids,
                **(
                    {
                        "prefill_chunk_hashes": pre_hashes,
                        "prefill_chunk_offsets": pre_offsets,
                    }
                    if pre_hashes and pre_offsets
                    else {}
                ),
            )

    def _wait_for_save_impl(self, save_context: dict[str, Any]) -> None:
        if getattr(self, "_dsa_dcp_size", None):
            from lmcache_ascend.v1.dcp_save import save_batch

            save_batch(self, save_context)
            return
        super()._wait_for_save_impl(save_context)

    def _finish_save_batch(self, _save_context: dict[str, Any]) -> None:
        if getattr(self, "_dsa_dcp_size", None):
            if getattr(self.lmcache_engine, "_process_store_writes", None):
                # Base wait_for_save must not mark its final fence complete or
                # acknowledge HBM reuse after an uncertain cooperative capture.
                raise RuntimeError("DCP save ownership remains unresolved")
            return  # Cooperative captures/publication settled in the boundary above.
        if getattr(self, "_force_layerwise_prefill_store", False):
            self._finish_layerwise_prefill_batch()
            return
        # Preserve the final attention producer dependency before resetting
        # per-step bookkeeping.  Prefix-hit/cold-resume steps can reach this
        # deferred path when not every registered cache callback fires.  The
        # previous reset silently discarded reshape_cache_event and caused a
        # live descriptor to be fenced by an unrelated current-stream event.
        source_ready_event = getattr(
            self, "_latest_live_source_ready_event", None
        )
        source_ready_event_source = getattr(
            self, "_latest_live_source_ready_event_source", "missing"
        )
        direct_ready_events = dict(
            getattr(self, "_latest_direct_source_ready_events", {})
        )
        expected_direct_layers = set(self._latent_layer_names)
        if self.config.dsa_two_groups:
            expected_direct_layers.update(self._indexer_layer_names)
        source_ready_events: tuple[Any, ...] = ()
        if expected_direct_layers and expected_direct_layers.issubset(
            direct_ready_events
        ):
            unique_events: dict[int, Any] = {}
            for producer_event in direct_ready_events.values():
                unique_events.setdefault(id(producer_event), producer_event)
            source_ready_events = tuple(unique_events.values())
        self._direct_store_step_supported = None
        self._direct_store_observed_layers.clear()
        self._latest_live_source_ready_event = None
        self._latest_live_source_ready_event_source = "missing"
        getattr(self, "_latest_direct_source_ready_events", {}).clear()
        if self.kv_role != "kv_consumer" and self.lmcache_engine is not None:
            try:
                self.lmcache_engine.wait_for_pending_sync_stores()
            finally:
                completed = self._completed_layerwise_stores
                self._completed_layerwise_stores = {}
            sync_fb = getattr(
                self, "_sync_recompute_fallback_from_engine", None
            )
            if callable(sync_fb):
                sync_fb()
            all_requests = self._direct_prefill_requests() or []
            metadata = self._parent._get_connector_metadata()
            handoff = getattr(metadata, "_live_source_event_handoff", None)
            if hasattr(metadata, "_live_source_event_handoff"):
                delattr(metadata, "_live_source_event_handoff")
            expected_targets = self._producer_fence_handoff_targets(
                all_requests
            )
            if (
                expected_targets
                and isinstance(handoff, tuple)
                and len(handoff) == 2
                and handoff[0] == expected_targets
                and handoff[1] is not None
            ):
                _, source_ready_event = handoff
                source_ready_event_source = (
                    "forward_context.sfa_reshape_cache_event"
                )
                # The request/frontier-matched event causally joins preceding
                # cache writes on this forward stream, including callbacks.
                source_ready_events = (source_ready_event,)
            meta_requests = getattr(metadata, "requests", None) or ()
            fallback_req_ids = {
                req_id
                for req_id in (
                    [r.req_id for r in all_requests]
                    + [r.req_id for r in meta_requests]
                    + [rid for (rid, _) in completed]
                )
                if self._is_fallback_req_id(req_id)
            }
            if fallback_req_ids:
                self._cleanup_fallback_direct_requests(
                    sorted(fallback_req_ids)
                )
            requests = [
                r for r in all_requests if r.req_id not in fallback_req_ids
            ]
            request_ids = {request.req_id for request in requests}
            adopted_requests = set()
            for (req_id, _), result in completed.items():
                if req_id in request_ids:
                    self.lmcache_engine.adopt_completed_layerwise_store(result)
                    adopted_requests.add(req_id)
            if requests:
                # Reuse completed layerwise progress before fencing a window
                # whose callbacks did not cover every registered cache.
                self._submit_direct_prefill_requests(
                    requests,
                    adopted_requests,
                    finish_batch=True,
                    source_ready_event=source_ready_event,
                    source_ready_event_source=source_ready_event_source,
                    source_ready_events=source_ready_events,
                )
            final_ids = {
                request.req_id for request in requests if request.is_last_prefill
            }
            if final_ids:
                fenced_ids = final_ids - self._unfenced_live_stores.keys()
                if fenced_ids:
                    self.lmcache_engine.wait_for_direct_stores(fenced_ids)
                for request in requests:
                    if (
                        request.req_id not in final_ids
                        or request.req_id in self._unfenced_live_stores
                    ):
                        continue
                    for group, committed_end in (
                        self.lmcache_engine.direct_store_committed_ends(
                            request.req_id
                        ).items()
                    ):
                        self._record_prefill_save_group_completed(
                            request,
                            group,
                            LayerwiseStoreResult(
                                request_id=request.req_id,
                                kv_group=group,
                                committed_end=committed_end,
                            ),
                        )
                    self._mark_prefill_committed(request)

    def _handle_save_request_error(
        self,
        request: ReqMeta,
        _error: Exception,
    ) -> bool:
        logger.exception(
            "wait_for_save failed for request %s; skipping save",
            request.req_id,
        )
        return True

    def _finish_aborted_cold_load(self, req_id: str) -> None:
        """Retire the aborted receiver's stores before its send acknowledgement."""
        # Match request_finished(): these modes never promise a send ack.
        if not self.store_async or self.kv_role == "kv_consumer":
            return
        if self.lmcache_engine is None:
            super()._finish_aborted_cold_load(req_id)
            return
        self._late_finished_sending.update(
            self._finalize_worker_requests_after_store({req_id})
        )

    def _release_finished_worker_requests(self, req_ids: Iterable[str]) -> None:
        force_store = bool(getattr(self, "_force_layerwise_prefill_store", False))
        admission_on = bool(getattr(self, "_prefill_admission_enabled", False))
        if not force_store and not admission_on:
            return super()._release_finished_worker_requests(req_ids)
        req_ids = tuple(req_ids)
        if req_ids and force_store:
            # Cancellation may happen before the normal final-prefill fence.
            self.lmcache_engine.poll_layerwise_prefill_puts(
                final=True, req_ids=req_ids
            )
            self._forget_layerwise_store_results(req_ids)
        super()._release_finished_worker_requests(req_ids)
        if admission_on:
            self._prefill_admission_retired.update(req_ids)

    def _forget_layerwise_store_results(self, req_ids: Iterable[str]) -> None:
        pending = getattr(self, "_layerwise_local_store_results", {})
        for req_id in req_ids:
            for group in (0, 1):
                pending.pop((req_id, group), None)

    def _finalize_worker_requests_after_store(
        self, finished_req_ids: set[str]
    ) -> set[str]:
        """Release worker state once its store pipeline no longer owns it."""
        if self.lmcache_engine is None:
            return super()._finalize_worker_requests_after_store(
                finished_req_ids
            )
        live_finished = finished_req_ids & self._unfenced_live_stores.keys()
        failed_sending: set[str] = set()
        if live_finished:
            requests = [self._unfenced_live_stores[req_id] for req_id in live_finished]
            try:
                for request in requests:
                    try:
                        selected, slot_mappings, mapping_base = (
                            self._direct_request_inputs(
                                request, self._direct_group_caches()
                            )
                        )
                        pre_hashes = getattr(
                            request, "prefill_chunk_hashes", None
                        )
                        pre_offsets = getattr(
                            request, "prefill_chunk_offsets", None
                        )
                        self.lmcache_engine.store_direct_prefill(
                            request.req_id,
                            request.token_ids,
                            selected,
                            slot_mappings,
                            request.request_configs,
                            final=True,
                            slot_mapping_base=mapping_base,
                            accepted_store_end=len(request.token_ids),
                            **(
                                {
                                    "prefill_chunk_hashes": pre_hashes,
                                    "prefill_chunk_offsets": pre_offsets,
                                }
                                if pre_hashes and pre_offsets
                                else {}
                            ),
                        )
                    except Exception as error:
                        self._handle_save_request_error(request, error)
                        try:
                            self.lmcache_engine.wait_for_pending_stores(
                                (request.req_id,)
                            )
                        except Exception:
                            logger.exception(
                                "Failed to drain rejected persistent store for %s",
                                request.req_id,
                            )
                            continue
                        self.lmcache_engine.drop_direct_store_states((request.req_id,))
                        failed_sending.add(request.req_id)
                        continue
                    for group, committed_end in (
                        self.lmcache_engine.direct_store_committed_ends(
                            request.req_id
                        ).items()
                    ):
                        self._record_prefill_save_group_completed(
                            request,
                            group,
                            LayerwiseStoreResult(
                                request_id=request.req_id,
                                kv_group=group,
                                committed_end=committed_end,
                            ),
                        )
                    self._mark_prefill_committed(request)
            finally:
                for req_id in live_finished:
                    self._unfenced_live_stores.pop(req_id, None)
        finished_sending = set(
            self.lmcache_engine.get_finished_stores(finished_req_ids) or ()
        )
        finished_sending.update(failed_sending)
        releasable_req_ids = (
            finished_sending if self.store_async else finished_req_ids
        )
        coordinator = getattr(self.lmcache_engine, "_remote_fill_coordinator", None)
        if coordinator is not None and (releasable_req_ids or coordinator.retiring):
            releasable_req_ids = coordinator.filter_finished(
                releasable_req_ids, self.lmcache_engine._direct_store_states,
                block=not self.store_async,
            )
            if self.store_async:
                finished_sending = releasable_req_ids
        if releasable_req_ids:
            self._release_finished_worker_requests(releasable_req_ids)
            self.lmcache_engine.drop_direct_store_states(releasable_req_ids)
            finalized = getattr(
                self, "_finalized_live_source_submissions", None
            )
            if finalized is not None:
                finalized.difference_update(releasable_req_ids)
        for req_id in finished_req_ids - releasable_req_ids:
            # Retrieval pins are request-owned, not async-store-owned. Storage
            # submissions retain their own sources until their futures finish.
            self._drop_worker_retrieve_state(req_id)
        return finished_sending

    def handle_preemptions(self, preempted_req_ids: set[str]) -> None:
        if self.lmcache_engine is None:
            return
        if preempted_req_ids and getattr(self, "_force_layerwise_prefill_store", False):
            self.lmcache_engine.poll_layerwise_prefill_puts(
                final=True, req_ids=preempted_req_ids
            )
            self._forget_layerwise_store_results(preempted_req_ids)
        worker = getattr(self.lmcache_engine, "checkpoint_worker", None)
        metadata = (
            self._parent._get_connector_metadata()
            if self._parent.has_connector_metadata()
            else None
        )
        if metadata is not None and metadata.preemption_captures:
            self.lmcache_engine.enable_checkpoint_prefix_agreement()
        waited_req_ids = None
        if worker is not None and metadata is not None:
            for req_id, generation in metadata.preemption_cancels:
                worker.cancel(req_id, generation)
            captures = metadata.preemption_captures
            if captures:
                self._activate_checkpoint_io()
                # This also drains direct stores before capture/HBM reuse.
                waited_req_ids = self.lmcache_engine.wait_for_pending_stores(
                    preempted_req_ids
                )
                caches = self._direct_group_caches()
                for capture in captures:
                    if capture.req_id in preempted_req_ids:
                        worker.capture(capture, caches, self._block_size, self._worker_retrieve_state.get(capture.req_id))

        logger.debug(
            "LMCache-Ascend handling preemptions: req_ids=%s",
            sorted(preempted_req_ids),
        )

        # Lookup pins are request-scoped; release via _drop_worker_retrieve_state.
        for req_id in preempted_req_ids:
            self._drop_worker_retrieve_state(req_id)

        if not self.store_async or self.kv_role == "kv_consumer":
            return

        if waited_req_ids is None:
            waited_req_ids = self.lmcache_engine.wait_for_pending_stores(
                preempted_req_ids
            )
        for req_id in preempted_req_ids:
            getattr(self, "_scheduler_remote_fill_results", {}).pop(
                req_id, None
            )
            self._unfenced_live_stores.pop(req_id, None)
            fences = getattr(self, "_live_source_ready_fences", None)
            if fences is not None:
                fences.pop(req_id, None)
            finalized = getattr(
                self, "_finalized_live_source_submissions", None
            )
            if finalized is not None:
                finalized.discard(req_id)
        self.lmcache_engine.drop_direct_store_states(preempted_req_ids)
        if waited_req_ids:
            logger.info(
                "Handled preemptions after draining async stores: req_ids=%s",
                sorted(waited_req_ids),
            )

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        budget = getattr(self, "_prefill_admission", None)
        if budget is not None:
            budget.finish(request.request_id)
            self._prefill_admission_wait_logged.discard(request.request_id)
        _, return_params = super().request_finished(request, block_ids)
        descriptors = self._scheduler_live_sources.pop(request.request_id, None)
        remote_fill_result = getattr(
            self, "_scheduler_remote_fill_results", {}
        ).pop(request.request_id, None)
        params = getattr(request, "kv_transfer_params", None)
        if remote_fill_result is not None and isinstance(params, dict):
            handoff = params.get("lmcache.remote_fill")
            if (
                isinstance(handoff, dict)
                and handoff.get("transfer_id")
                == remote_fill_result.get("transfer_id")
            ):
                handoff["terminal"] = dict(remote_fill_result)
                return_params = _remote_fill_response_params(
                    params, remote_fill_result, return_params
                )
            else:
                logger.warning(
                    "Remote-fill result identity mismatch for request %s; "
                    "leaving direct destination unpublished",
                    request.request_id,
                )
        if descriptors:
            parallel = self._vllm_config.parallel_config
            tp_size = int(parallel.tensor_parallel_size)
            dp_rank = int(
                getattr(parallel, "data_parallel_index", None) or 0
            )
            expected = {
                (tp_rank, dp_rank) for tp_rank in range(tp_size)
            }
            actual = {
                (int(item["tp_rank"]), int(item["dp_rank"]))
                for item in descriptors
            }
            if actual != expected or len(descriptors) != len(expected):
                logger.warning(
                    "Incomplete live source ranks for %s: expected=%s actual=%s; "
                    "using persistent fallback",
                    request.request_id,
                    sorted(expected),
                    sorted(actual),
                )
                descriptors = None
        if (
            descriptors
            and isinstance(params, dict)
            and params.get("request_live_split", False)
        ):
            # MultiConnector children share this request. Publish the source
            # here so the following Mooncake child can canonicalize it even
            # when the generic vLLM MultiConnector is selected.
            params["ascend_live_split_source_v1"] = {
                "descriptors": descriptors
            }
        if (
            isinstance(return_params, dict)
            and isinstance(params, dict)
            and params.get("do_remote_decode")
            and isinstance(getattr(request, "num_cached_tokens", None), int)
            and request.num_cached_tokens >= 0
        ):
            # LMCache-Ascend keeps the P-side public handoff in the
            # do_remote_decode form. Preserve the existing sanitized handoff
            # and add the P-side prefix-cache hit count for the D worker.
            return_params["remote_prefill_cached_tokens"] = (
                request.num_cached_tokens
            )
        delay_free = self.store_async and self.kv_role != "kv_consumer"
        return delay_free, return_params

    def _submit_dsa_cold_compact_load(self, request: ReqMeta) -> None:
        if hasattr(request.load_spec, "checkpoint_generation"):
            # The local index tail uses the existing CPU-load stream/fences.
            # Preserve the existing guard against concurrent runtime graph capture.
            request.load_spec.dsa_group1_direct_hbm = False
            worker = getattr(self.lmcache_engine, "checkpoint_worker", None)
            if worker is not None:
                worker.begin_restore(
                    request.req_id,
                    request.load_spec.checkpoint_generation,
                    request.load_spec.dsa_cold_load_generation,
                )
                self._activate_checkpoint_io()
        super()._submit_dsa_cold_compact_load(request)

    def _run_dsa_cold_compact_load(
        self,
        plan: Any,
        npu_device_id: Any,
        indexer_future: Any,
        previous_latent_future: Any = None,
        live_state: Any = None,
    ) -> Any:
        if (getattr(self.lmcache_engine, "storage_process", None) is not None
                or not hasattr(plan["request"].load_spec, "checkpoint_generation")):
            state = super()._run_dsa_cold_compact_load(
                plan,
                npu_device_id,
                indexer_future,
                previous_latent_future,
                live_state,
            )
            return state
        owners = []
        try:
            if npu_device_id is not None:
                torch.npu.set_device(npu_device_id)
            if previous_latent_future is not None:
                try:
                    previous_latent_future.exception()
                except BaseException:
                    pass  # Preserve ordering without inheriting an older failure.
            request = plan["request"]
            _, owners = self.lmcache_engine.prepare_checkpoint_restore(request)
            if owners:
                self.lmcache_engine.checkpoint_worker.hold_restore(
                    request.req_id,
                    request.load_spec.checkpoint_generation,
                    request.load_spec.dsa_cold_load_generation,
                    owners,
                )
                owners = []
            state = super()._run_dsa_cold_compact_load(
                plan,
                npu_device_id,
                indexer_future,
                None,
                live_state,
            )
            return state
        except BaseException as error:
            gate = plan["latent_shared_ready"]
            if not gate.done():
                gate.set_exception(error)
            raise
        finally:
            for page in owners:
                page.ref_count_down()

    def _run_dsa_cold_indexer_load(self, plan: Any, npu_device_id: Any) -> Any:
        request = plan["request"]
        if (getattr(self.lmcache_engine, "storage_process", None) is not None
                or not hasattr(request.load_spec, "checkpoint_generation")):
            return super()._run_dsa_cold_indexer_load(plan, npu_device_id)
        if self.config.pd_role is None:
            # Standalone keeps both groups in the ordinary shared-CPU path.
            # Normalize the checkpoint before even speculative CPU prefetch can
            # observe its tail; no per-rank direct-HBM reader is initialized here.
            plan["latent_shared_ready"].result()
            return super()._run_dsa_cold_indexer_load(plan, npu_device_id)
        error = None
        try:
            plan["latent_shared_ready"].result()
            if npu_device_id is not None:
                torch.npu.set_device(npu_device_id)
            chunk = self._lmcache_chunk_size
            base = request.load_spec.checkpoint_prefix_end // chunk * chunk
            if base:
                self.lmcache_engine.load_group1_pages_direct(
                    plan["tokens"][:base],
                    plan["indexer_slots_cpu"][:base],
                    plan["indexer_kvcaches"],
                    request.request_configs,
                    request.req_id,
                )
            tail = dict(plan)
            tail["token_mask"] = plan["token_mask"].clone()
            tail["token_mask"][:base] = False
            tail["token_count"] -= base
        except BaseException as exc:
            error = exc
        agreed = self.lmcache_engine.finish_checkpoint_prefix(request, error is None)
        if error is not None:
            raise error
        if not agreed:
            raise RuntimeError("Checkpoint prefix failed on another TP rank")
        _, readiness = super()._run_dsa_cold_indexer_load(tail, npu_device_id)
        # Both the persistent prefix and the CPU tail have reached readiness.
        return plan["token_mask"], readiness

    def _record_checkpoint_restore_miss(
        self, request: Any, generation: int, error: BaseException
    ) -> bool:
        """Report only the pretransfer miss shared by every TP rank."""
        if not isinstance(error, CheckpointRestoreMiss) or not hasattr(
            request.load_spec, "checkpoint_generation"
        ):
            return False
        worker = self.lmcache_engine.checkpoint_worker
        if worker is not None:
            notify = getattr(worker, "restore_event", None)
            if notify is not None:
                notify(
                    request.req_id, request.load_spec.checkpoint_generation,
                    generation, "failed",
                )
            worker.results.append(
                CheckpointResult(
                    request.req_id,
                    request.load_spec.checkpoint_generation,
                    "restore_miss",
                    error.available_end,
                    str(error),
                    load_generation=generation,
                )
            )
        return True

    def _activate_checkpoint_io(self) -> None:
        """Poll only while a real preemption owns capture/persistence work."""
        if "_checkpoint_io_originals" in self.__dict__:
            return
        from types import MethodType
        from weakref import proxy

        inst_start = self.__dict__.get("start_load_kv")
        inst_meta = self.__dict__.get("build_connector_worker_meta")
        inst_stores = self.lmcache_engine.__dict__.get("get_finished_stores")
        self._checkpoint_io_originals = (
            type(self).start_load_kv if inst_start is None else inst_start,
            (
                type(self).build_connector_worker_meta
                if inst_meta is None
                else inst_meta
            ),
            (
                type(self.lmcache_engine).get_finished_stores
                if inst_stores is None
                else inst_stores
            ),
            inst_start is not None,
            inst_meta is not None,
            inst_stores is not None,
        )
        # Weak method receivers avoid new ownership cycles with Python GC off.
        receiver = proxy(self)
        self.start_load_kv = MethodType(type(self)._checkpoint_start_load, receiver)
        self.build_connector_worker_meta = MethodType(
            type(self)._checkpoint_worker_meta, receiver
        )
        self.lmcache_engine.get_finished_stores = MethodType(
            type(self)._checkpoint_finished_stores, receiver
        )

    def _checkpoint_start_load(self, forward_context: Any, **kwargs: Any) -> None:
        worker = self.lmcache_engine.checkpoint_worker
        metadata = self._parent._get_connector_metadata()
        for req_id, generation in metadata.preemption_cancels:
            worker.cancel(req_id, generation)
        for release in metadata.preemption_releases:
            worker.release_restore(*release)
        for seal in metadata.preemption_seals:
            worker.seal(seal)
        orig_start, _, _, had_inst_start, _, _ = self._checkpoint_io_originals
        if had_inst_start:
            orig_start(forward_context, **kwargs)
        else:
            orig_start(self, forward_context, **kwargs)

    def _checkpoint_finished_stores(self, finished_req_ids: set) -> set:
        for req_id in finished_req_ids:
            self.lmcache_engine.checkpoint_worker.cancel(req_id)
        _, _, orig_stores, _, _, had_inst_stores = self._checkpoint_io_originals
        if had_inst_stores:
            return orig_stores(finished_req_ids)
        return orig_stores(self.lmcache_engine, finished_req_ids)

    def _checkpoint_worker_meta(self) -> KVConnectorWorkerMetadata | None:
        (
            orig_start,
            orig_meta,
            orig_stores,
            had_inst_start,
            had_inst_meta,
            had_inst_stores,
        ) = self._checkpoint_io_originals
        metadata = orig_meta() if had_inst_meta else orig_meta(self)
        worker = self.lmcache_engine.checkpoint_worker
        results = worker.poll()
        if results:
            if metadata is None:
                metadata = CheckpointWorkerMetadata(checkpoint_results=results)
            else:
                metadata = CheckpointWorkerMetadata(
                    metadata.descriptors, metadata.remote_fill_results, results,
                    prefill_admission=metadata.prefill_admission,
                )
        sources_drained = getattr(worker, "sources_drained", None)
        if (
            not worker.jobs
            and not worker.restore_owners
            and (sources_drained is None or sources_drained())
        ):
            # Reveal the original class methods (or restore pre-existing
            # instance hooks), rather than retaining bound checkpoint methods
            # when cyclic GC is disabled.
            if had_inst_start:
                self.start_load_kv = orig_start
            else:
                del self.start_load_kv
            if had_inst_meta:
                self.build_connector_worker_meta = orig_meta
            else:
                del self.build_connector_worker_meta
            if had_inst_stores:
                self.lmcache_engine.get_finished_stores = orig_stores
            else:
                del self.lmcache_engine.get_finished_stores
            del self._checkpoint_io_originals
        return metadata

    def _validate_preemption_checkpoint_setup(self, config: Any, vllm_config: Any) -> None:
        """Reject unsupported checkpoint setups before manager/service creation."""
        parallel = vllm_config.parallel_config
        spec = vllm_config.speculative_config
        shared_cpu = config.get_extra_config_value("enable_shared_cpu_cache", config.enable_shared_cpu_cache)
        standalone = config.pd_role is None
        if standalone or getattr(config, "decode_checkpoint_writeback", False):
            from lmcache.v1.mooncake_layout import (
                mooncake_layer_pages_enabled, mooncake_page_layout_enabled,
            )
            from lmcache.v1.storage_backend.connector.base_connector import (
                resolve_save_chunk_meta,
            )
            if (
                not str(config.remote_url).startswith("mooncakestore://")
                or not mooncake_page_layout_enabled(config)
                or resolve_save_chunk_meta(config)
                or (standalone and not mooncake_layer_pages_enabled(config))
            ):
                raise ValueError(
                    "Checkpoint write-back/standalone restore requires the Mooncake "
                    "page-first backend; standalone also requires shared merged pages"
                )
        load_mode_supported = (
            config.dsa_group1_load_mode in (
                "p2p_preferred", "persistent_serial", "persistent_parallel_prefetch"
            )
            if standalone else config.dsa_group1_load_mode == "persistent_direct_hbm"
        )
        if not (
            self.kv_role == "kv_both" and config.pd_role in (None, "receiver")
            and config.store_async and config.use_layerwise and shared_cpu
            and config.enable_sparse_attention and config.dsa_two_groups
            and config.enable_dsa_cold_compact_load
            and config.get_extra_config_value("save_only_first_rank", True)
            and not vllm_config.cache_config.enable_prefix_caching
            and load_mode_supported
            and parallel.pipeline_parallel_size == parallel.prefill_context_parallel_size == 1
            and (parallel.decode_context_parallel_size == 1 or (
                config.pd_role == "receiver" and config.decoder_storage_mode == "process"
                and config.enable_async_loading and config.local_cpu
                and config.shared_cpu_cache_strict
                and parallel.decode_context_parallel_size == parallel.tensor_parallel_size
                and parallel.decode_context_parallel_size in (2, 4, 8)
            ))
            and (spec is None or (
                spec.method in ("mtp", "deepseek_mtp") and spec.num_speculative_tokens == 1
                and not spec.parallel_drafting and not spec.disable_padded_drafter_batch
            ))
        ):
            raise ValueError(
                "decode_preemption_checkpoint requires the two-group shared-CPU "
                "kv_both server with async stores, cold-compact loading, "
                "persistent_direct_hbm on a receiver or CPU loading standalone, "
                "PP/PCP=1 with DCP=1 or cooperative DCP=TP process storage, "
                "and ordinary or one-token padded MTP decoding"
            )
        if not callable(getattr(type(self._parent), "handle_preemptions_with_metadata", None)):
            raise ValueError("decode_preemption_checkpoint requires the dynamic LMCache checkpoint connector")
        scheduler = vllm_config.scheduler_config.get_scheduler_cls()
        if not getattr(scheduler, "supports_checkpoint_restore_retry", False):
            raise ValueError(
                "decode_preemption_checkpoint requires the updated Ascend "
                "RecomputeScheduler or AsyncRecomputeScheduler for safe restore retries"
            )
        if self._role == KVConnectorRole.WORKER:
            # Lazy worker-only import; the scheduler must not initialize NPU ops.
            from lmcache_ascend import c_ops

            if not hasattr(c_ops, "dense_mla_dsa_group_direct_kv_transfer_prepared") or (
                parallel.decode_context_parallel_size > 1
                and not hasattr(c_ops, "layerwise_prefill_dma_copy")
            ):
                raise ValueError("Rebuild LMCache-Ascend native extension before enabling decode_preemption_checkpoint")
