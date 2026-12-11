# SPDX-License-Identifier: Apache-2.0
"""Translate logical CPU DMA runs to native page addresses without walking tokens."""


def _bundle_runs(field):
    """Count consecutive native pages that stay consecutive for every parent."""
    entries = []
    span = 0
    next_base, next_stride = -1, 0
    for base, stride in reversed(field):
        span = span + 1 if base + 1 == next_base and stride == next_stride else 1
        entries.append((base, stride, span))
        next_base, next_stride = base, stride
    return tuple(reversed(entries))


def bind_resident_maps(address, device):
    """Bind one bundle template and prepare its contiguous DMA runs at registration."""
    import torch

    fields = [field for layer in address.layers for field in layer]
    if not fields or not fields[0]:
        raise ValueError("Empty resident indexer bundle template")
    width = len(fields[0])
    if (
        address.logical_blocks <= 0
        or address.logical_blocks % width
        or any(len(field) != width for field in fields)
    ):
        raise ValueError("Resident indexer template width disagrees with the pool")
    lookup = getattr(address, "lookup", None)
    if lookup is not None and lookup.host.ndim == 3:
        if (
            lookup.host.shape != (len(fields), width, 2)
            or lookup.host.dtype != torch.int64
        ):
            raise ValueError("Worker template disagrees with registered indexer planes")
        device_map = lookup.on_device(device)
    else:
        # Older workers expose the same per-child coefficients in address.layers.
        if lookup is not None and lookup.host.shape != (
            len(fields),
            address.logical_blocks,
        ):
            raise ValueError("Worker page map disagrees with registered indexer planes")
        last_parent = address.logical_blocks // width - 1
        max_page = torch.iinfo(torch.int32).max
        if any(
            base + last_parent * stride > max_page
            for field in fields
            for base, stride in field
        ):
            raise ValueError("Resident indexer page IDs exceed int32")
        device_map = torch.tensor(fields, dtype=torch.int64, device=device)

    unique = {}
    maps, indices = [], []
    for field in fields:
        if field not in unique:
            unique[field] = len(maps)
            maps.append(_bundle_runs(field))
        indices.append(unique[field])
    return device_map, tuple(maps), tuple(indices) if len(maps) < len(fields) else ()


def physical_runs(
    logical_runs: list[tuple[int, int]],
    template: tuple[tuple[int, int, int], ...],
    block_size: int = 128,
) -> list[tuple[int, int]]:
    result = []
    width = len(template)
    for slot, remaining in logical_runs:
        block, token = divmod(slot, block_size)
        parent, child = divmod(block, width)
        while remaining:
            base, stride, span = template[child]
            physical = (base + parent * stride) * block_size + token
            count = min(remaining, span * block_size - token)
            if result and result[-1][0] + result[-1][1] == physical:
                previous, length = result[-1]
                result[-1] = previous, length + count
            else:
                result.append((physical, count))
            remaining -= count
            child += span
            if child == width:
                parent += 1
                child = 0
            token = 0
    return result
