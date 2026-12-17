# SPDX-License-Identifier: Apache-2.0
# Standard
from collections.abc import Callable
from copy import deepcopy
import os
from typing import Any, TYPE_CHECKING, Optional

# Third Party
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.logger import init_logger

if TYPE_CHECKING:
    # Third Party
    from vllm.v1.kv_cache_interface import KVCacheConfig

# First Party
from lmcache_ascend import _build_info

if _build_info.__framework_name__ == "pytorch":
    # First Party
    import lmcache_ascend  # noqa: F401
elif _build_info.__framework_name__ == "mindspore":
    # First Party
    import lmcache_ascend.mindspore  # noqa: F401
else:
    raise ValueError("Unsupported Framework")

# Third Party
from lmcache.integration.vllm.lmcache_connector_v1 import LMCacheConnectorV1Dynamic
from lmcache.v1.gpu_connector.sparse import PreparedSparseSource

logger = init_logger(__name__)


class LMCacheAscendConnectorV1Dynamic(LMCacheConnectorV1Dynamic):
    supports_dsa_index_lmcache = True

    @staticmethod
    def _startup_config(vllm_config: VllmConfig):
        # This module imports lmcache_ascend before LMCache's config singleton,
        # so the same extended config class is used by probing and construction.
        from lmcache.integration.vllm.utils import lmcache_get_or_create_config
        from lmcache.v1.config_base import validate_and_set_config_value

        config = deepcopy(lmcache_get_or_create_config())
        transfer = vllm_config.kv_transfer_config
        for key, value in (getattr(transfer, "kv_connector_extra_config", None) or {}).items():
            if key.startswith("lmcache."):
                validate_and_set_config_value(config, key[8:], value)
        return config

    @classmethod
    def supports_resident_indexer_pages(cls, vllm_config: VllmConfig) -> bool:
        config = cls._startup_config(vllm_config)
        return bool(
            config.dsa_two_groups
            and config.use_layerwise
            and config.pd_role != "sender"
        )

    @classmethod
    def get_dsa_compact_startup_policy(
        cls, vllm_config: VllmConfig
    ) -> Optional[tuple[int, int]]:
        return cls._compact_policy_from_config(vllm_config, cls._startup_config(vllm_config))

    @staticmethod
    def _compact_policy_from_config(vllm_config: VllmConfig, config: Any) -> Optional[tuple[int, int]]:
        transfer = vllm_config.kv_transfer_config
        extra = getattr(config, "extra_config", None)
        shared_cpu = (
            extra.get("enable_shared_cpu_cache", config.enable_shared_cpu_cache)
            if isinstance(extra, dict) else config.enable_shared_cpu_cache
        )
        # Probe the same effective values used at runtime. DCP cannot use the
        # ordinary full-cache fallback, so report every failed prerequisite
        # instead of letting the worker turn None into an opaque startup error.
        requirements = [
            ("kv_role", getattr(transfer, "kv_role", None), ("kv_consumer", "kv_both")),
            ("kv_load_failure_policy", getattr(transfer, "kv_load_failure_policy", None), ("fail",)),
            ("pd_role", getattr(config, "pd_role", None), ("receiver",)),
            ("dsa_group1_load_mode", getattr(config, "dsa_group1_load_mode", None),
             ("persistent_direct_hbm", "p2p_preferred")),
            ("enable_shared_cpu_cache (effective)", bool(shared_cpu), (True,)),
            ("enable_prefix_caching", bool(getattr(getattr(vllm_config, "cache_config", None),
                                                 "enable_prefix_caching", False)), (False,)),
        ]
        requirements.extend(
            (name, bool(getattr(config, name, False)), (True,))
            for name in ("enable_dsa_cold_compact_load", "enable_sparse_attention",
                         "dsa_two_groups", "use_layerwise")
        )
        rejected = [(name, value, allowed) for name, value, allowed in requirements if value not in allowed]
        if rejected:
            parallel = getattr(vllm_config, "parallel_config", None)
            if getattr(parallel, "decode_context_parallel_size", 1) > 1:
                details = "; ".join(
                    f"{name}={value!r} (requires {' or '.join(repr(item) for item in allowed)})"
                    for name, value, allowed in rejected
                )
                raise ValueError("Decoder DCP compact startup policy rejected: " + details)
            return None
        if vllm_config.parallel_config.decode_context_parallel_size > 1:
            strict_override = config.get_extra_config_value("shared_cpu_cache_strict", None)
            if (
                config.decoder_storage_mode != "process" or not config.enable_async_loading
                or not config.local_cpu or not config.enable_shared_cpu_cache
                or not config.shared_cpu_cache_strict
                or (strict_override is not None and not strict_override)
                or not config.get_extra_config_value("save_only_first_rank", True)
                or config.chunk_size % vllm_config.cache_config.block_size
            ):
                raise ValueError("Decoder DCP requires async process storage with one strict shared CPU source")
        hf_config = getattr(vllm_config.model_config, "hf_text_config", None)
        if hf_config is None:
            hf_config = vllm_config.model_config.hf_config
        topk = int(getattr(hf_config, "index_topk", 0) or 0)
        if topk <= 0:
            return None
        scratch = (1 + max(int(getattr(vllm_config, "num_speculative_tokens", 0)), 0)) * topk
        if os.getenv("VLLM_ASCEND_SFA_PREFETCH_TYPE") in ("3", "4"):
            from vllm.v1.core.dsa_shared_pool import dsa_scratch_tokens
            scratch = dsa_scratch_tokens(scratch)
        try:
            threshold = max(int(os.environ.get("LMCACHE_DSA_KV_POLICY_THRESHOLD", "0")), 0)
        except (TypeError, ValueError):
            threshold = 0
        return scratch, threshold

    def get_dsa_compact_runtime_policy(self, vllm_config: VllmConfig) -> Optional[tuple[int, int]]:
        engine = self._lmcache_engine
        policy = self._compact_policy_from_config(vllm_config, engine.config)
        dcp = vllm_config.parallel_config.decode_context_parallel_size
        if (
            (dcp > 1 and getattr(engine, "_dsa_dcp_size", None) != dcp)
            or policy != (getattr(engine, "_dsa_scratch_capacity", None),
                          getattr(engine, "_dsa_kv_policy_threshold", None))
        ):
            return None
        return policy

    def register_kv_caches(self, kv_caches):
        super().register_kv_caches(kv_caches)
        impl = self._lmcache_engine
        if impl._layerwise_prefill_dma:
            from vllm.v1.core.dsa_shared_pool import (
                DSASharedBlockLayout, layerwise_prefill_bundle_multiplier,
            )
            from lmcache_ascend.v1.npu_connector.layerwise_dma import (
                build_group_cycles,
                cache_page_size_bytes,
            )

            latent = impl._kvcaches_for_group(0)[0]
            indexer_layers = impl._kvcaches_for_group(1)
            # DMA cycle geometry stays in canonical BF16 logical units. Mixed
            # C8 rows use prepared packets; their INT8+scale tuple is not a raw
            # plane-width descriptor and must never define this geometry.
            indexer = next((layer for layer in indexer_layers if len(layer) == 1), None)
            if indexer is None:
                raise ValueError("Uniform-C8 banked prefill requires explicit logical geometry")
            # Match the scheduler's layout construction, including its slab split.
            layout = DSASharedBlockLayout(
                latent_page_size_bytes=cache_page_size_bytes(latent),
                indexer_page_size_bytes=cache_page_size_bytes(indexer),
                capacity_bundles=1,
                bundle_multiplier=layerwise_prefill_bundle_multiplier(),
            )
            impl.lmcache_engine.gpu_connector.prefill_dma_cycles = build_group_cycles(
                latent, indexer,
                impl._lmcache_chunk_size,
                layout.bundle_multiplier,
                (layout.k_nope_dim, layout.k_pe_dim),
            )

    @property
    def uses_layerwise_model_callbacks(self) -> bool:
        """Whether model-layer Python callbacks are part of this execution."""
        return bool(getattr(self._lmcache_engine, "use_layerwise", False))

    @property
    def supports_staged_sfa_sparse_load(self) -> bool:
        """Advertise the exact staged-SFA selective-load contract."""
        engine = self._lmcache_engine
        config = getattr(engine, "config", None)
        return bool(
            getattr(engine, "use_layerwise", False)
            and getattr(engine, "kv_role", None) in ("kv_both", "kv_consumer")
            and getattr(config, "dsa_two_groups", False)
            and getattr(config, "enable_sparse_attention", False)
        )

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: Optional["KVCacheConfig"] = None,
    ) -> None:
        transfer = getattr(vllm_config, "kv_transfer_config", None)
        parallel = getattr(vllm_config, "parallel_config", None)
        if transfer is not None and parallel is not None:
            extra = dict(getattr(transfer, "kv_connector_extra_config", None) or {})
            dp_rank = getattr(parallel, "data_parallel_index", None)
            if dp_rank is None:
                dp_rank = getattr(parallel, "data_parallel_rank_local", 0)
            extra["lmcache_remote_fill_destination_dp_rank"] = int(dp_rank or 0)
            extra["lmcache_remote_fill_destination_dp_size"] = int(
                getattr(parallel, "data_parallel_size", 1) or 1
            )
            transfer.kv_connector_extra_config = extra
        super().__init__(
            vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config
        )

    def prepare_sparse_graph_step(
        self,
        target_layer_names: tuple[str, ...],
        *,
        allow_empty: bool = False,
        request_ids: tuple[str, ...] | None = None,
        frontiers: tuple[int, ...] | None = None,
    ) -> PreparedSparseSource | None | tuple[PreparedSparseSource | None, ...]:
        """Prepare and lease graph sources, leaving MTP draft loads independent."""
        return self._lmcache_engine.prepare_sparse_graph_step(
            target_layer_names,
            allow_empty=allow_empty,
            request_ids=request_ids,
            frontiers=frontiers,
        )

    def prewarm_prompt_tail(
        self, req_id: str, positions: tuple[int, ...] | memoryview, target_slots: tuple[int, ...] | memoryview
    ) -> bool:
        return self._lmcache_engine.prewarm_prompt_tail(req_id, positions, target_slots)

    def prewarm_fixed_prompt(self, req_id: str, plan) -> bool:
        return self._lmcache_engine.prewarm_prompt_tail(req_id, fixed_plan=plan)

    def prepare_warm_sparse_graph_step(
        self,
        metadata: Any,
        target_layer_names: tuple[str, ...],
        request_ids: tuple[str, ...],
        frontiers: tuple[int, ...],
    ) -> Any:
        """Preview a warm worker-local graph step without starting transfers."""
        prepare = getattr(self._lmcache_engine, "prepare_warm_sparse_graph_step", None)
        return (
            prepare(metadata, target_layer_names, request_ids, frontiers)
            if callable(prepare)
            else None
        )

    def capture_live_source_event_handoff(self, forward_context: Any) -> bool:
        """Forward an armed post-forward producer event to the implementation."""

        return bool(
            self._lmcache_engine.capture_live_source_event_handoff(
                forward_context
            )
        )

    def seal_sparse_destination_layout(self) -> None:
        """Forward the final staged-capture storage contract when supported."""
        seal = getattr(self._lmcache_engine, "seal_sparse_destination_layout", None)
        if callable(seal):
            seal()

    def set_sparse_host_source_preparer(
        self, prepare: Callable[[PreparedSparseSource], None]
    ) -> None:
        """Let cold loads prepare the CPU descriptors used by captured ring DMA."""
        self._lmcache_engine.prepare_sparse_host_source = prepare

    def get_remote_fill_placement_info(
        self,
    ) -> dict[str, int | str | bool] | None:
        """Return the decoder's pointer-free remote-fill placement."""

        engine = getattr(self._lmcache_engine, "lmcache_engine", None)
        discover = getattr(engine, "get_remote_fill_placement_info", None)
        return discover() if callable(discover) else None

    def get_remote_fill_metrics(self) -> dict[str, int] | None:
        """Return fixed-cardinality decoder protocol metrics when active."""

        engine = getattr(self._lmcache_engine, "lmcache_engine", None)
        snapshot = getattr(engine, "get_remote_fill_metrics", None)
        return snapshot() if callable(snapshot) else None

    def remote_fill_requires_paired_restart(self) -> bool:
        """Expose an armed-transfer fatal latch to the worker supervisor."""

        engine = getattr(self._lmcache_engine, "lmcache_engine", None)
        check = getattr(engine, "remote_fill_requires_paired_restart", None)
        return bool(check()) if callable(check) else False
