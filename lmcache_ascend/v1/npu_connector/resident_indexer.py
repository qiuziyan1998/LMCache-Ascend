# SPDX-License-Identifier: Apache-2.0
"""Translate logical CPU DMA runs to native page addresses without walking tokens."""


def physical_runs(
    logical_runs: list[tuple[int, int]],
    coefficients: tuple[tuple[int, int], ...],
    block_size: int = 128,
) -> list[tuple[int, int]]:
    width = len(coefficients)
    result = []
    for slot, remaining in logical_runs:
        while remaining:
            block, token = divmod(slot, block_size)
            parent, child = divmod(block, width)
            base, stride = coefficients[child]
            physical = (base + parent * stride) * block_size + token
            count = min(remaining, block_size - token)
            if result and result[-1][0] + result[-1][1] == physical:
                previous, length = result[-1]
                result[-1] = previous, length + count
            else:
                result.append((physical, count))
            slot += count
            remaining -= count
    return result
