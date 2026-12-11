# SPDX-License-Identifier: Apache-2.0
"""Copy one rank's fixed prompt rows across all latent KV layers."""

import numpy as np
import torch


def _copy_runs(positions, slots, chunk_size, total_tokens, slot_capacity):
    """Rows are (chunk, offset within chunk, first physical slot, length)."""
    pos = np.asarray(positions, dtype=np.int64)
    dst = np.asarray(slots, dtype=np.int64)
    if pos.size != dst.size or not pos.size:
        raise ValueError("Prompt prewarm needs one destination slot per position")
    steps = np.diff(pos)
    if pos[0] < 0 or pos[-1] >= total_tokens or np.any(steps <= 0):
        raise ValueError("Prompt prewarm positions must be sorted, unique and in range")
    if dst.min() < 0 or dst.max() >= slot_capacity:
        raise ValueError(
            "Prompt prewarm destination slot is outside the latent KV pool"
        )
    # The block allocator supplies distinct slots, but consecutive logical pages
    # can jump backwards or forwards in the physical pool.
    cuts = (steps != 1) | (np.diff(dst) != 1) | (pos[1:] % chunk_size == 0)
    bounds = np.r_[0, np.flatnonzero(cuts) + 1, pos.size]
    start = bounds[:-1]
    return np.column_stack(
        (pos[start] // chunk_size, pos[start] % chunk_size, dst[start], np.diff(bounds))
    )


def _bind_destinations(caches):
    """Group 0 contains vLLM's contiguous latent planes with a common page geometry."""
    addresses = [(k_nope.data_ptr(), k_pe.data_ptr()) for k_nope, k_pe in caches]
    num_blocks, block_size = caches[0][0].shape[:2]
    return np.asarray(addresses, dtype=np.int64), num_blocks * block_size


def try_fused_prompt_prewarm(
    connector, source, caches, positions, slots, *, fixed_plan=None
):
    """Return False only before payload submission, for a layerwise fallback."""
    from lmcache_ascend import c_ops

    chunk_size = source.validated_chunk_size
    if chunk_size is None or not source.chunk_token_counts:
        return False
    layout = connector._group_layouts.get(0)
    if layout is None:
        layout = connector._lazy_initialize_buffer_with_staging(
            caches, kv_group=0, init_staging=False
        )
    row_bytes = layout.prompt_prewarm_row_bytes
    if row_bytes is None:
        return False
    # Sealing guarantees the worker's layer tensors cannot be replaced. Only
    # reuse pointer metadata under that contract. Other layouts bind afresh.
    binding = getattr(connector, "_sealed_sparse_destination_layout", None)
    sealed = binding is not None and binding.kvcaches_ref is caches
    saved = getattr(connector, "_prompt_prewarm_destinations", None)
    if sealed and saved is not None and saved[0] is binding:
        _, destinations, capacity = saved
    else:
        destinations, capacity = _bind_destinations(caches)
        if sealed:
            connector._prompt_prewarm_destinations = (binding, destinations, capacity)

    if fixed_plan is None:
        runs = _copy_runs(positions, slots, chunk_size, source.total_tokens, capacity)
    else:
        runs = fixed_plan.copy_runs(chunk_size, capacity)
    # One small async metadata upload. The pinned allocator tracks this copy.
    num_layers = len(caches)
    host = torch.empty((num_layers + len(runs), 4), dtype=torch.int64, pin_memory=True)
    descriptors = host.numpy()
    layers = descriptors[:num_layers]
    layers[:, 0] = [layer.chunk_ptrs_npu.data_ptr() for layer in source.layers]
    layers[:, 1:3] = destinations
    # PE follows the physical K plane even for a truncated logical prefix.
    physical = source.physical_chunk_token_counts
    layers[:, 3] = (
        [row[-1] for row in physical] if physical else source.chunk_token_counts[-1]
    )
    descriptors[num_layers:] = runs
    packed = host.to(layout.kv_device, non_blocking=True)
    if source.owner_lease is not None:
        connector.native_source_lifetime.note(source, torch.npu.current_stream())
    c_ops.fused_prompt_prewarm(
        packed, num_layers, len(source.chunk_token_counts), chunk_size, *row_bytes
    )
    return True
