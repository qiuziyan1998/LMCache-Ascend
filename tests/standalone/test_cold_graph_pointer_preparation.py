# SPDX-License-Identifier: Apache-2.0
"""Execute the derived cold-load hook with explicit stream/fence collaborators."""

import ast
import os
from contextlib import closing, contextmanager
import logging
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("enabled", [False, True])
def test_warm_deferral_uses_existing_full_graph_setting(monkeypatch, enabled):
    path = Path(__file__).resolve().parents[2] / (
        "lmcache_ascend/integration/vllm/vllm_v1_adapter.py"
    )
    cls = next(
        n for n in ast.parse(path.read_text(encoding="utf8")).body
        if isinstance(n, ast.ClassDef) and n.name == "LMCacheAscendConnectorV1Impl"
    )
    cls.body = [n for n in cls.body if getattr(n, "name", None) == "__init__"]

    class BeforeBaseInitialization(Exception):
        pass

    class Base:
        def __init__(self, *args, **kwargs):
            assert self._defer_prepared_sparse_setup is enabled
            raise BeforeBaseInitialization

    monkeypatch.setenv("VLLM_ASCEND_SFA_FULL_GRAPH", str(int(enabled)))
    namespace = dict(
        LMCacheConnectorV1Impl=Base, os=os, logger=NS(debug=lambda *a: None)
    )
    module = ast.parse("from __future__ import annotations")
    module.body.append(cls)
    exec(compile(module, str(path), "exec"), namespace)
    with pytest.raises(BeforeBaseInitialization):
        namespace[cls.name](None, None, None)


@pytest.mark.parametrize(
    "enabled,resident,explicit,unbundled",
    [
        (True, False, False, True),
        (False, False, False, True),
        (True, True, False, True),
        (True, False, True, True),
        (True, False, False, False),
    ],
)
def test_derived_preparation_precedes_final_fence(
    monkeypatch,
    enabled,
    resident,
    explicit,
    unbundled,
):
    path = (
        Path(__file__).resolve().parents[2]
        / "lmcache_ascend/integration/vllm/vllm_v1_adapter.py"
    )
    cls = next(
        n
        for n in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(n, ast.ClassDef) and n.name == "LMCacheAscendConnectorV1Impl"
    )
    method = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "_record_dsa_cold_dense_load_readiness"
    )
    cls.body = [method]
    trace = []
    source, stream, owners = object(), object(), (object(),)
    event = object() if explicit else None

    @contextmanager
    def context(value):
        assert value is stream
        trace.append("enter")
        yield
        trace.append("exit")

    def prepare(value, chunk, width):
        assert value is source and chunk == 1024 and width == 1024
        trace.append("prepare")

    class Base:
        def _record_dsa_cold_dense_load_readiness(self, value, readiness, additional):
            assert value is state and readiness is event and additional is owners
            trace.append("fence")

    module = ModuleType("lmcache_ascend.v1.npu_connector.sparse_graph")
    module.prepare_source_pointer_pairs = prepare
    monkeypatch.setitem(sys.modules, module.__name__, module)
    scope = {"LMCacheConnectorV1Impl": Base, "torch": NS(npu=NS(stream=context))}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), scope)
    adapter = scope[cls.name]()
    adapter._prepare_cold_graph_pointers = enabled
    adapter._lmcache_chunk_size = 1024
    adapter.lmcache_engine = NS(gpu_connector=NS(load_stream=stream))
    key = torch.empty((1, 128, 1, 512), dtype=torch.bfloat16)
    adapter._kvcaches_for_group = lambda group: [(key, key)] if unbundled else [key]
    state = NS(
        prepared_sparse_sources={0: source}, dense_prefix_resident_tokens=int(resident)
    )
    adapter._record_dsa_cold_dense_load_readiness(state, event, owners)
    expected = (
        ["enter", "prepare", "exit", "fence"]
        if enabled and not resident and not explicit and unbundled
        else ["fence"]
    )
    assert trace == expected


@pytest.mark.parametrize("process_source", [False, True])
@pytest.mark.parametrize("mode", ["disabled", "unsupported", "fused", "submit_error"])
@pytest.mark.parametrize("input_kind", ["tuple", "buffer", "plan"])
def test_prompt_tail_uses_global_rows_and_existing_slots_in_every_layer(
    monkeypatch, caplog, process_source, mode, input_kind
):
    path = Path(__file__).resolve().parents[2] / (
        "lmcache_ascend/integration/vllm/vllm_v1_adapter.py"
    )
    cls = next(
        n for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "LMCacheAscendConnectorV1Impl"
    )
    method = next(
        n for n in cls.body if getattr(n, "name", None) == "prewarm_prompt_tail"
    )
    logger = logging.getLogger(__name__)
    scope = dict(torch=torch, np=np, closing=closing, logger=logger, logging=logging)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)

    waits = []
    stream = NS(synchronize=lambda: waits.append("fence"))
    monkeypatch.setattr(torch, "npu", NS(current_stream=lambda: stream), raising=False)
    cache = torch.full((2, 8), -1)
    cpu_rows = torch.arange(24).view(2, 12)
    source = NS(
        layers=cpu_rows, total_tokens=12,
        owner_lease=object() if process_source else None,
    )
    state = NS(
        shared_request_active=True, dense_prefix_resident_tokens=0, token_count=12
    )

    def copy_rows(**kwargs):
        assert kwargs["prepared_sparse_source"] is source and kwargs["kv_group"] == 0
        for cpu_layer, hbm_layer in zip(cpu_rows, kwargs["kvcaches"], strict=True):
            selected, _, slots = yield
            assert waits == ["source_ready"] and slots is kwargs["slot_mapping"]
            hbm_layer[slots] = cpu_layer[selected]
        yield

    submissions = []

    def fused_copy(connector, prepared, destinations, positions, slots, *, fixed_plan=None):
        assert waits == ["source_ready"] and prepared is source
        if input_kind == "plan":
            assert fixed_plan is plan and positions == slots == ()
            positions, slots = (8, 11), (2, 5)
        if mode == "unsupported":
            return False
        submissions.append("fused")
        if mode == "submit_error":
            raise RuntimeError("submission failed")
        destinations[:, list(slots)] = cpu_rows[:, list(positions)]
        return True

    monkeypatch.setitem(sys.modules, "lmcache_ascend.v1.npu_connector.prompt_prewarm",
                        NS(try_fused_prompt_prewarm=fused_copy))
    engine = NS(
        is_healthy=lambda: True,
        gpu_connector=NS(
            batched_to_gpu_head_token_wise=copy_rows,
            checkpoint_plane_widths=lambda _: (1,),
        ),
        metadata=NS(worker_id=2),
        _shared_cpu_dtype_for_kv_group=lambda _: torch.int64,
    )
    adapter = NS(
        config=NS(pd_role="receiver"), device="cpu", lmcache_engine=engine,
        _fuse_fixed_prompt_prewarm=mode != "disabled",
        _is_dsa_two_groups=lambda: True, _worker_retrieve_state={"req": state},
        _prepared_sparse_source=lambda *_: source, _kvcaches_for_group=lambda _: cache,
        _consume_dsa_cold_dense_load_readiness=lambda _: waits.append("source_ready"),
    )
    warm = scope["prewarm_prompt_tail"]
    assert not warm(adapter, "req", (8, 12), (2, 5))  # Partially unavailable.
    assert not waits
    positions, slots = (8, 11), (2, 5)
    if input_kind == "buffer":
        positions = memoryview(np.asarray(positions, dtype=np.int64))
        slots = memoryview(np.asarray(slots, dtype=np.int64))
    kwargs = {}
    if input_kind == "plan":
        def token_rows():
            assert mode in ("disabled", "unsupported")
            return (8, 11), (2, 5)

        plan = NS(num_rows=2, ranges=NS(head_end=0, tail_end=13), token_rows=token_rows)
        assert not warm(adapter, "req", fixed_plan=plan)
        assert not waits
        plan.ranges.tail_end = 12
        positions, slots = (), ()
        kwargs["fixed_plan"] = plan
    if mode == "submit_error":
        with pytest.raises(RuntimeError, match="submission failed"):
            warm(adapter, "req", positions, slots, **kwargs)
        assert not cache.ne(-1).any()
        assert submissions == ["fused"]
        assert waits == (["source_ready"] if process_source else ["source_ready", "fence"])
        return
    with caplog.at_level(logging.INFO):
        assert warm(adapter, "req", positions, slots, **kwargs)
    assert submissions == (["fused"] if mode == "fused" else [])
    assert ("mode=fused" if mode == "fused" else "mode=layerwise") in caplog.text
    assert cache.tolist() == [
        [-1, -1, 8, -1, -1, 11, -1, -1], [-1, -1, 20, -1, -1, 23, -1, -1]
    ]
    assert waits == (["source_ready"] if process_source else ["source_ready", "fence"])
    assert "req_id=req rank=2 rows=2 layers=2 h2d_bytes=32" in caplog.text
    state.dense_prefix_resident_tokens = 12
    assert not warm(adapter, "req", (8, 11), (2, 5))
