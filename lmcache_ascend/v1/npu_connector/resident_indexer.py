# SPDX-License-Identifier: Apache-2.0
"""Translate logical CPU DMA runs to native page addresses without walking tokens."""


def bind_resident_maps(address, device):
    """Bind the shared device allocation and prepare cheap CPU page lookups once."""
    import torch

    fields = [field for layer in address.layers for field in layer]
    lookup = getattr(address, "lookup", None)
    if lookup is None:
        # Older workers pass only coefficients. Expand them during registration.
        coefficients = torch.tensor(fields, dtype=torch.int64, device="cpu")
        parents = torch.arange(address.logical_blocks // len(fields[0]), device="cpu")
        pages = parents[None, :, None] * coefficients[:, None, :, 1]
        pages.add_(coefficients[:, None, :, 0])
        if int(pages.max()) > torch.iinfo(torch.int32).max:
            raise ValueError("Resident indexer page IDs exceed int32")
        host = pages.flatten(1).int()
        device_map = host.to(device)
    else:
        host = lookup.host
        if host.shape != (len(fields), address.logical_blocks):
            raise ValueError("Worker page map disagrees with the registered indexer planes")
        device_map = lookup.on_device(device)

    unique = {}
    maps, indices = [], []
    for i, field in enumerate(fields):
        if field not in unique:
            unique[field] = len(maps)
            maps.append(memoryview(host[i].numpy()).toreadonly())
        indices.append(unique[field])
    return device_map, tuple(maps), tuple(indices) if len(maps) < len(fields) else ()


def physical_runs(
    logical_runs: list[tuple[int, int]],
    page_map: memoryview,
    block_size: int = 128,
) -> list[tuple[int, int]]:
    result = []
    for slot, remaining in logical_runs:
        while remaining:
            block, token = divmod(slot, block_size)
            physical = page_map[block] * block_size + token
            count = min(remaining, block_size - token)
            if result and result[-1][0] + result[-1][1] == physical:
                previous, length = result[-1]
                result[-1] = previous, length + count
            else:
                result.append((physical, count))
            slot += count
            remaining -= count
    return result
