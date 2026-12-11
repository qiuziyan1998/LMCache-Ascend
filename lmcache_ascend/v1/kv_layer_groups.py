# SPDX-License-Identifier: Apache-2.0
# Standard
from collections import defaultdict

# Third Party
from lmcache.logging import init_logger
from lmcache.v1.kv_layer_groups import KVLayerGroupInfo
from lmcache.v1.indexer_c8 import IndexerC8Layout
import torch

logger = init_logger(__name__)


def _get_tuple_storage_shape(kv_cache: tuple[torch.Tensor, ...]) -> torch.Size:
    """Return the flattened LMCache storage shape for tuple-based KV caches.

    For MLA/DSA, LMCache stores multiple KV tensors as a single contiguous
    hidden dimension, so we must derive the flattened hidden size from the
    whole tuple instead of only looking at the first tensor.
    """
    first_shape = kv_cache[0].shape

    for tensor in kv_cache[1:]:
        if tensor.shape[:2] != first_shape[:2]:
            raise ValueError(
                "All KV tensors in a tuple must share [num_blocks, block_size], "
                f"got {first_shape} and {tensor.shape}"
            )

    if len(kv_cache) == 2 and kv_cache[0].shape == kv_cache[1].shape:
        return first_shape

    total_hidden_dim = sum(tensor.shape[-2] * tensor.shape[-1] for tensor in kv_cache)
    return torch.Size([first_shape[0], first_shape[1], total_hidden_dim])


def _get_kv_cache_group_key_and_info(
    kv_cache: torch.Tensor | tuple[torch.Tensor, ...],
) -> tuple[tuple[object, ...], torch.Size, torch.dtype]:
    """Build a stable grouping key plus the LMCache storage shape/dtype."""
    if isinstance(kv_cache, tuple):
        dtypes = tuple(tensor.dtype for tensor in kv_cache)
        if dtypes == (torch.int8, torch.float16):
            key, scale = kv_cache
            if (
                key.ndim != 4 or key.shape[1:3] != (128, 1)
                or scale.shape != (*key.shape[:3], 1)
            ):
                raise ValueError(
                    "Indexer C8 requires matching PA_BSND key/scale planes"
                )
            layout = IndexerC8Layout(key.shape[-1])
            shapes = tuple(tensor.shape for tensor in kv_cache)
            return (
                (shapes, dtypes),
                torch.Size([key.shape[0], key.shape[1], layout.token_bytes]),
                torch.uint8,
            )
        if len(set(dtypes)) != 1:
            raise ValueError(
                "Tuple-based KV caches with mixed dtypes are not supported by "
                "LMCache-Ascend."
            )

        shapes = tuple(tensor.shape for tensor in kv_cache)
        storage_shape = _get_tuple_storage_shape(kv_cache)
        return (shapes, dtypes), storage_shape, dtypes[0]

    if isinstance(kv_cache, torch.Tensor):
        return ((kv_cache.shape,), (kv_cache.dtype,)), kv_cache.shape, kv_cache.dtype

    raise RuntimeError(f"Unknown KVCache type: {type(kv_cache)}")


def patched_hidden_dim_size(self) -> int:
    """Return the size of the hidden dimension in this group."""
    # hidden_dim_size = num_heads * head_size
    if len(self.shape) == 5:
        # MHA
        return self.shape[3] * self.shape[4]
    elif len(self.shape) == 4:
        # NOTE(gingfung): Ascend separated format for KVCaches
        # i.e. a tuple of kv (numblocks, blocksize, heads, headdim)
        #      very unlikely, but potentially MLA with (1, ....)
        if self.shape[0] == 1:
            raise ValueError(f"Invalid shape for hidden dim size: {self.shape}")

        return self.shape[2] * self.shape[3]
    elif len(self.shape) == 3:
        # MLA
        return self.shape[2]
    else:
        raise ValueError(f"Invalid shape: {self.shape}")


def build_kv_layer_groups(
    self,
    kv_caches: dict[str, torch.Tensor],
    *,
    indexer_c8_layout: IndexerC8Layout | None = None,
    resident_logical_blocks: int | None = None,
) -> None:
    """Build KV layer groups structure by analyzing each layer's shape and dtype.

    Layers with the same shape and dtype are grouped together. This is useful
    because different layers may have different structures (especially the
    last dimension head_size may differ between groups), and different groups
    may have different dtypes.

    If layer groups are already built (non-empty list), this method does nothing.

    Args:
        kv_caches: Dictionary mapping layer names to KV cache tensors.
    """
    # Skip if already built (non-empty list)
    if len(self.kv_layer_groups) > 0:
        return

    if len(kv_caches) == 0:
        logger.debug("No KV caches available, skipping KV layer groups building")
        return

    # Group layers by (shape, dtype) in a single loop
    groups_dict: dict[tuple[object, ...], list[tuple[str, int]]] = defaultdict(list)
    group_infos: dict[tuple[object, ...], tuple[torch.Size, torch.dtype]] = {}

    indexer_layer = 0
    for idx, (layer_name, kv_cache) in enumerate(kv_caches.items()):
        if resident_logical_blocks is not None and "indexer" in layer_name:
            planes = kv_cache if isinstance(kv_cache, tuple) else (kv_cache,)
            quantized = indexer_c8_layout is not None and indexer_c8_layout.is_c8(
                indexer_layer
            )
            if len(planes) != 1 + quantized or planes[0].shape[1:] != (128, 1, 128):
                raise ValueError(f"Unexpected resident indexer planes for {layer_name}")
            if quantized and (
                planes[0].dtype != torch.int8
                or planes[1].dtype != torch.float16
                or planes[1].shape[1:] != (128, 1, 1)
            ):
                raise ValueError(
                    f"Unexpected resident indexer precision for {layer_name}"
                )
            if not quantized and planes[0].dtype not in (torch.bfloat16, torch.float16):
                raise ValueError(
                    f"Unexpected floating indexer precision for {layer_name}"
                )
            key = ("resident_indexer",)
            if indexer_c8_layout is not None:
                width = (
                    256 if indexer_c8_layout.mixed else indexer_c8_layout.token_bytes
                )
                shape, dtype = (
                    torch.Size([resident_logical_blocks, 128, width]),
                    torch.uint8,
                )
            else:
                shape, dtype = (
                    torch.Size([resident_logical_blocks, 128, 128]),
                    planes[0].dtype,
                )
            groups_dict[key].append((layer_name, idx))
            group_infos[key] = (shape, dtype)
            indexer_layer += 1
            continue
        key, shape, dtype = _get_kv_cache_group_key_and_info(kv_cache)
        if (
            indexer_c8_layout is not None
            and indexer_c8_layout.mixed
            and "indexer" in layer_name
        ):
            quantized = indexer_c8_layout.is_c8(indexer_layer)
            planes = kv_cache if isinstance(kv_cache, tuple) else (kv_cache,)
            if (planes[0].dtype == torch.int8) != quantized:
                raise ValueError("Registered indexer dtype disagrees with model policy")
            key = ("mixed_indexer",)
            # Per-layer byte extents live in metadata; this width is a staging bound.
            shape = torch.Size([planes[0].shape[0], planes[0].shape[1], 256])
            dtype = torch.uint8
            indexer_layer += 1
        groups_dict[key].append((layer_name, idx))
        group_infos[key] = (shape, dtype)

    if indexer_c8_layout is not None and indexer_c8_layout.mixed:
        if indexer_layer != len(indexer_c8_layout.c8_layers):
            raise ValueError("Registered indexer layers disagree with precision policy")

    # Build KVLayerGroupInfo list
    # Sort groups by the first layer index to maintain order
    def _get_first_layer_index(shape_dtype_key):
        """Get the index of the first layer in a layer group."""
        layer_group = groups_dict[
            shape_dtype_key
        ]  # list of (layer_name, layer_index) tuples
        first_layer_info = layer_group[0]  # first (layer_name, layer_index) tuple
        layer_index = first_layer_info[1]  # extract the layer index
        return layer_index

    sorted_keys = sorted(groups_dict.keys(), key=_get_first_layer_index)

    kv_layer_groups: list[KVLayerGroupInfo] = []
    for key in sorted_keys:
        shape, dtype = group_infos[key]
        layers = groups_dict[key]
        layer_names, layer_indices = zip(*layers, strict=False)

        group_info = KVLayerGroupInfo(
            layer_names=list(layer_names),
            layer_indices=list(layer_indices),
            shape=shape,
            dtype=dtype,
        )
        kv_layer_groups.append(group_info)

    # Store the built groups
    self.kv_layer_groups = kv_layer_groups

    # Print the group structure
    logger.info("KV layer groups: %s", kv_layer_groups)
