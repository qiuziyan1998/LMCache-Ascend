# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the exact descriptors consumed by the multilayer transfer."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch


path = (
    Path(__file__).resolve().parents[2]
    / "lmcache_ascend/v1/npu_connector/prompt_prewarm.py"
)
spec = importlib.util.spec_from_file_location("prompt_prewarm", path)
prewarm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prewarm)


@pytest.mark.parametrize("dcp,rank", [(1, 0), (4, 0), (4, 1), (4, 2), (4, 3)])
def test_runs_expand_to_exact_physical_slots(dcp, rank):
    chunk, page, total = 1024, 128, 16271
    q = np.arange(total)
    pos = q[((q < page) | (q >= 5340)) & (q // page % dcp == rank)]
    blocks = np.random.default_rng(4).permutation(128)
    i = np.arange(len(pos))
    slots = blocks[i // page] * page + i % page
    spans = prewarm._copy_runs(pos, slots, chunk, total, 128 * page)
    assert len(spans) < len(pos) // 30
    assert np.all(spans[:, 1] + spans[:, 3] <= chunk)
    np.testing.assert_array_equal(
        np.concatenate([np.arange(n) + c * chunk + off for c, off, _, n in spans]), pos
    )
    np.testing.assert_array_equal(
        np.concatenate([np.arange(n) + slot for _, _, slot, n in spans]), slots
    )


def test_one_submission_uses_actual_table_and_plane_addresses(monkeypatch):
    chunk, width, layers = 8, 32, 3
    dtype = torch.bfloat16
    device = torch.device("cpu")
    cached = [
        (
            torch.empty(4, 8, 1, w, dtype=dtype),
            torch.empty(4, 8, 1, w // 2, dtype=dtype),
        )
        for w in [width] * layers
    ]
    layout = NS(
        prompt_prewarm_row_bytes=(width * dtype.itemsize, width // 2 * dtype.itemsize),
        num_layers=layers,
        kv_device=device,
    )
    order = []
    connector = NS(
        _group_layouts={0: layout},
        lmcache_chunk_size=chunk,
        _sealed_sparse_destination_layout=NS(kvcaches_ref=cached),
        native_source_lifetime=NS(note=lambda src, st: order.append("hold")),
    )
    source = NS(
        layers=[NS(chunk_ptrs_npu=torch.arange(2)) for _ in range(layers)],
        pointer_device=device,
        validated_chunk_size=chunk,
        chunk_token_counts=(8, 3),
        physical_chunk_token_counts=((8, 4), (8, 8), (8, 3)),
        total_tokens=11,
        owner_lease=object(),
    )
    args = []

    def submit(*values):
        order.append("submit")
        args.append(values)

    monkeypatch.setitem(
        sys.modules, "lmcache_ascend", NS(c_ops=NS(fused_prompt_prewarm=submit))
    )
    monkeypatch.setattr(
        torch, "npu", NS(current_stream=lambda: object()), raising=False
    )
    empty = torch.empty
    monkeypatch.setattr(
        torch, "empty", lambda *a, pin_memory=False, **kw: empty(*a, **kw)
    )

    def apply():
        return prewarm.try_fused_prompt_prewarm(
            connector, source, cached, (0, 6, 7, 8, 10), (17, 3, 4, 5, 2)
        )

    assert apply()
    assert order == ["hold", "submit"]
    ((metadata, *dimensions),) = args
    assert dimensions == [3, 2, 8, 64, 32]
    assert metadata.tolist() == [
        *[
            [src.chunk_ptrs_npu.data_ptr(), k.data_ptr(), pe.data_ptr(), tail]
            for src, (k, pe), tail in zip(source.layers, cached, (4, 8, 3), strict=True)
        ],
        [0, 0, 17, 1],
        [0, 6, 3, 2],
        [1, 0, 5, 1],
        [1, 2, 2, 1],
    ]
    source.owner_lease = None
    source.physical_chunk_token_counts = ()
    monkeypatch.setattr(
        prewarm,
        "_bind_destinations",
        lambda *_: pytest.fail("sealed destinations rebound"),
    )
    assert apply()
    assert order == ["hold", "submit", "submit"]
    assert args[-1][0][:3, 3].tolist() == [3, 3, 3]
    expected_runs = metadata[3:].numpy().copy()

    def copy_runs(chunk_size, capacity):
        assert (chunk_size, capacity) == (chunk, 32)
        return expected_runs

    monkeypatch.setattr(
        prewarm, "_copy_runs", lambda *_: pytest.fail("per-token inputs scanned")
    )
    assert prewarm.try_fused_prompt_prewarm(
        connector, source, cached, (), (), fixed_plan=NS(copy_runs=copy_runs)
    )
    np.testing.assert_array_equal(args[-1][0][3:].numpy(), expected_runs)
    source.validated_chunk_size = None
    assert not apply()
    assert len(args) == 3


def test_bind_destinations_preserves_layer_and_plane_order():
    dtype = torch.bfloat16
    pool = torch.empty(4 * 4 * 32, dtype=dtype).view(4, 1, 4, 1, 32)
    planes = list(pool.unbind(0))
    pairs = [(planes[0], planes[1]), (planes[2], planes[3])]
    ptrs, slots = prewarm._bind_destinations(pairs)
    assert slots == 4
    assert ptrs.ravel().tolist() == [p.data_ptr() for p in planes]
