# SPDX-License-Identifier: Apache-2.0
"""Exercise production byte-vector plans with CPU cache tensors."""

import ast
import ctypes
import subprocess
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def connector():
    source = (
        Path(__file__).parents[2] / "lmcache_ascend/v1/npu_connector/npu_connectors.py"
    )
    cls = next(
        n
        for n in ast.parse(source.read_text(encoding="utf-8")).body
        if isinstance(n, ast.ClassDef) and n.name == "VLLMPagedMemLayerwiseNPUConnector"
    )
    names = {
        "_direct_page_tensor_layout",
        "_plan_direct_page_buffers",
        "_reject_direct_page_plan",
        "plan_direct_page_sources",
        "plan_direct_page_destinations",
        "get_shape",
        "plan_compact_page_layout",
        "checkpoint_plane_widths",
        "_allocate_layerwise_staging_buffer",
    }
    methods = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    tree = ast.parse("from __future__ import annotations")
    tree.body.append(
        ast.ClassDef(
            name="Connector", bases=[], keywords=[], body=methods, decorator_list=[]
        )
    )
    formats = SimpleNamespace(MLA_KV=0, MLA_LATENT=1, DSA_INDEX=2, DSA_KV=3)
    ns = dict(
        torch=torch,
        pairwise=pairwise,
        KVCacheFormat=formats,
        _DENSE_DIRECT_LOAD_DISABLE=False,
    )
    exec(compile(ast.fix_missing_locations(tree), str(source), "exec"), ns)
    conn = ns["Connector"]()
    layout = SimpleNamespace(
        kv_format=formats.DSA_INDEX,
        indexer_c8=True,
        layer_token_bytes=(130, 130),
        layer_slot_factors=(1, 1),
        k_hidden_dims=130,
        v_hidden_dims=0,
        dsa_hidden_dims=130,
    )
    conn._group_layouts = {1: layout}
    conn._lazy_initialize_buffer_with_staging = lambda *args, **kwargs: layout
    conn._expected_group_layers = lambda _: 2
    conn.kv_format = formats.DSA_INDEX
    conn.dtype = torch.bfloat16
    return conn


@pytest.mark.parametrize("tokens", [1, 7, 127, 128, 129, 255])
@pytest.mark.parametrize("layerwise", [False, True])
def test_plan_encodes_partial_keys_then_scales_and_restores(
    connector, tokens, layerwise
):
    caches = [
        (
            torch.arange(4 * 128 * 128).to(torch.int8).reshape(4, 128, 1, 128),
            torch.arange(4 * 128, dtype=torch.float16).reshape(4, 128, 1, 1),
        )
        for _ in range(2)
    ]
    # Discontiguous slots exercise run splitting; final scale is exactly 2 bytes.
    slots = torch.arange(tokens, dtype=torch.long) * 2
    plan = connector.plan_direct_page_sources(
        caches, slots, [17], [17 + tokens], 1, layerwise, slot_mapping_base=17
    )
    assert plan is not None, connector._direct_page_plan_rejections
    ptrs, sizes, owners = plan
    assert all(
        a is b
        for a, b in zip(owners, (t for pair in caches for t in pair), strict=True)
    )
    packets = [
        b"".join(ctypes.string_at(p, n) for p, n in zip(ps, ns, strict=True))
        for ps, ns in zip(ptrs, sizes, strict=True)
    ]
    expected = []
    for key, scale in caches:
        key_bytes = (
            key.view(512, 128)[slots].contiguous().view(torch.uint8).numpy().tobytes()
        )
        scale_bytes = (
            scale.view(512, 1)[slots].contiguous().view(torch.uint8).numpy().tobytes()
        )
        expected.append(key_bytes + scale_bytes)
    assert packets == (expected if layerwise else [b"".join(expected)])
    assert sum(map(len, packets)) == 2 * tokens * 130
    destination = [(torch.full_like(k, 42), torch.full_like(s, 42)) for k, s in caches]
    dest_ptrs, dest_sizes, _ = connector.plan_direct_page_destinations(
        destination, slots, [0], [tokens], 1, layerwise
    )
    for packet, ps, ns in zip(packets, dest_ptrs, dest_sizes, strict=True):
        offset = 0
        for p, n in zip(ps, ns, strict=True):
            ctypes.memmove(p, packet[offset : offset + n], n)
            offset += n
        assert offset == len(packet)
    untouched = torch.ones(512, dtype=torch.bool)
    untouched[slots] = False
    for original, restored in zip(caches, destination, strict=True):
        for a, b in zip(original, restored, strict=True):
            assert torch.equal(a.flatten(0, 1)[slots], b.flatten(0, 1)[slots])
            assert torch.all(b.flatten(0, 1)[untouched] == 42)


@pytest.mark.parametrize("layerwise", [False, True])
def test_multi_page_plan_sums_invariant_widths_once(connector, layerwise):
    class Widths(list):
        scans = 0

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

    caches = [
        (torch.empty(8, 128, 1, 128, dtype=torch.int8),
         torch.empty(8, 128, 1, 1, dtype=torch.float16))
        for _ in range(2)
    ]
    meta, owners, capacity = connector._direct_page_tensor_layout(caches, 1)
    meta = Widths(meta)
    widths = Widths(connector._group_layouts[1].layer_token_bytes)
    connector._group_layouts[1].layer_token_bytes = widths
    connector._direct_page_tensor_layout = lambda *a: (meta, owners, capacity)
    # Discontiguous slots and a shorter final page retain per-page validation.
    slots = torch.arange(581)
    slots[300:] += 128
    starts = list(range(0, 581, 8))
    ends = [min(start + 8, 581) for start in starts]
    result = connector.plan_direct_page_destinations(
        caches, slots, starts, ends, 1, layerwise
    )
    assert result is not None
    assert meta.scans == widths.scans == 1
    assert sum(map(sum, result[1])) == 581 * 260
    # Hoisting must not bypass bounds checks in later pages.
    slots[-1] = capacity
    assert connector.plan_direct_page_destinations(
        caches, slots, starts, ends, 1, layerwise
    ) is None
    assert connector._direct_page_plan_rejections[1] == "slot_value_out_of_bounds"


def test_reject_mismatched_scale_capacity(connector):
    caches = [
        (
            torch.empty(4, 128, 1, 128, dtype=torch.int8),
            torch.empty(3, 128, 1, 1, dtype=torch.float16),
        )
    ] * 2
    assert (
        connector.plan_direct_page_sources(caches, torch.tensor([0]), [0], [1], 1)
        is None
    )
    assert connector._direct_page_plan_rejections[1] == "c8_key_scale_layout_mismatch"


def test_c8_compact_plan_does_not_treat_scale_as_another_layer(connector):
    caches = [
        (
            torch.empty(4, 128, 1, 128, dtype=torch.int8),
            torch.empty(4, 128, 1, 1, dtype=torch.float16),
        )
    ] * 2
    assert (
        connector.plan_compact_page_layout(caches, torch.tensor([0]), [0], [1], 1)
        is None
    )
    assert (
        connector._direct_page_plan_rejections[1]
        == "compact_layout_requires_single_plane"
    )
    assert connector.checkpoint_plane_widths(1) == (128, 2)


def test_c8_staging_reserves_bytes_not_bfloat16_elements(connector):
    layout = connector._group_layouts[1]
    allocated = []

    def allocate(shape, dtype, fmt):
        tensor = torch.empty(shape, dtype=dtype)
        allocated.append(tensor.numel() * tensor.element_size())
        return SimpleNamespace(tensor=tensor)

    layout.storage_dtype = torch.uint8
    layout.gpu_buffer_allocator = SimpleNamespace(allocate=allocate)
    connector._check_staging_transfer_tokens = lambda *args: None
    _, tensor = connector._allocate_layerwise_staging_buffer(
        num_tokens=7, kv_group=1, layout=layout, expected_fmt=None
    )
    assert tensor.dtype == torch.uint8
    assert allocated == [7 * 130]


@pytest.mark.parametrize("group", [0, 1])
@pytest.mark.parametrize("layerwise", [False, True])
def test_disabled_byte_plan_matches_baseline(connector, group, layerwise):
    root = Path(__file__).parents[2]
    source = subprocess.check_output(
        [
            "git",
            "-C",
            str(root),
            "show",
            "e18b939e8f8c2d20ba0a9ecd1692a6f3e5bb1dab:lmcache_ascend/v1/npu_connector/npu_connectors.py",
        ]
    ).decode()
    cls = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.ClassDef) and n.name == "VLLMPagedMemLayerwiseNPUConnector"
    )
    names = {
        "_direct_page_tensor_layout",
        "_plan_direct_page_buffers",
        "_reject_direct_page_plan",
    }
    methods = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    tree = ast.parse("from __future__ import annotations")
    tree.body.extend(methods)
    ns = dict(connector._plan_direct_page_buffers.__globals__)
    exec(compile(tree, "baseline_direct_plan", "exec"), ns)
    layout = SimpleNamespace(
        kv_format=group + 1,
        indexer_c8=False,
        k_hidden_dims=512,
        v_hidden_dims=64,
        dsa_hidden_dims=128,
    )
    connector._group_layouts = {group: layout}
    connector._lazy_initialize_buffer_with_staging = lambda *args, **kwargs: layout
    widths = [512, 64] if group == 0 else [128]
    caches = [
        tuple(torch.empty(4, 128, 1, w, dtype=torch.bfloat16) for w in widths)
        for _ in range(2)
    ]
    slots = torch.tensor([2, 3, 256, 300, 301])
    args = caches, slots, [0, 3], [3, 5], group, layerwise
    actual = connector._plan_direct_page_buffers(*args)
    assert actual is not None
    # Bind the original validation too, not merely the old outer planner.
    connector._direct_page_tensor_layout = ns["_direct_page_tensor_layout"].__get__(
        connector
    )
    expected = ns["_plan_direct_page_buffers"](connector, *args)
    assert expected is not None
    assert actual[:2] == expected[:2]
    assert all(a is b for a, b in zip(actual[2], expected[2], strict=True))


@pytest.mark.parametrize("factor", [1, 2])
@pytest.mark.parametrize("layerwise", [False, True])
def test_mixed_plan_preserves_bytes_and_logical_block_ownership(
    connector, factor, layerwise
):
    layout = connector._group_layouts[1]
    layout.layer_token_bytes = (256, 130)
    layout.layer_slot_factors = (1, factor)
    layout.dsa_hidden_dims = 256
    caches = [
        (torch.arange(4 * 128 * 128).to(torch.bfloat16).reshape(4, 128, 1, 128),),
        (
            torch.arange(4 * factor * 128 * 128)
            .to(torch.int8)
            .reshape(4 * factor, 128, 1, 128),
            torch.arange(4 * factor * 128)
            .to(torch.float16)
            .reshape(4 * factor, 128, 1, 1),
        ),
    ]
    slots = torch.tensor([126, 127, 128, 129, 300, 301, 511])
    pointers, sizes, owners = connector.plan_direct_page_sources(
        caches, slots, [0], [len(slots)], 1, layerwise
    )
    packets = [
        b"".join(ctypes.string_at(p, n) for p, n in zip(ps, ns, strict=True))
        for ps, ns in zip(pointers, sizes, strict=True)
    ]
    expected = []
    for i, layer in enumerate(caches):
        selected = slots + slots // 128 * 128 * (layout.layer_slot_factors[i] - 1)
        expected.append(
            b"".join(
                t.flatten(0, 1)[selected]
                .contiguous()
                .view(torch.uint8)
                .numpy()
                .tobytes()
                for t in layer
            )
        )
    assert packets == (expected if layerwise else [b"".join(expected)])
    destination = [tuple(torch.full_like(t, 42) for t in layer) for layer in caches]
    pointers, sizes, _ = connector.plan_direct_page_destinations(
        destination, slots, [0], [len(slots)], 1, layerwise
    )
    for packet, ps, ns in zip(packets, pointers, sizes, strict=True):
        offset = 0
        for ptr, size in zip(ps, ns, strict=True):
            ctypes.memmove(ptr, packet[offset : offset + size], size)
            offset += size
        assert offset == len(packet)
    for i, layer in enumerate(destination):
        selected = slots + slots // 128 * 128 * (layout.layer_slot_factors[i] - 1)
        untouched = torch.ones(layer[0].shape[0] * 128, dtype=torch.bool)
        untouched[selected] = False
        for original, actual in zip(caches[i], layer, strict=True):
            assert torch.equal(
                original.flatten(0, 1)[selected], actual.flatten(0, 1)[selected]
            )
            assert torch.all(actual.flatten(0, 1)[untouched] == 42)


def test_latent_plan_bounds_every_plane_not_only_keys(connector):
    layout = SimpleNamespace(
        kv_format=1,
        indexer_c8=False,
        k_hidden_dims=512,
        v_hidden_dims=64,
        dsa_hidden_dims=128,
    )
    connector._group_layouts = {0: layout}
    connector._lazy_initialize_buffer_with_staging = lambda *args, **kwargs: layout
    caches = [
        (
            torch.empty(4, 128, 1, 512, dtype=torch.bfloat16),
            torch.empty(3, 128, 1, 64, dtype=torch.bfloat16),
        )
        for _ in range(2)
    ]
    # Token 384 is inside the key plane but beyond the last value-plane block.
    assert (
        connector.plan_direct_page_destinations(
            caches, torch.tensor([384]), [0], [1], 0
        )
        is None
    )


@pytest.mark.parametrize("layerwise", [False, True])
def test_legacy_source_to_paired_bank_destination_preserves_wire_bytes(
    connector, layerwise
):
    t = 3
    blocks = 18 * t
    mapping = torch.empty(blocks, dtype=torch.int64)
    for u in range(t):
        ids = [
            *range(8 * u, 8 * u + 8),
            *range(8 * (t + u), 8 * (t + u) + 8),
            16 * t + u,
            17 * t + u,
        ]
        mapping[ids] = torch.tensor(
            [*range(16 * u, 16 * u + 16), 16 * t + 2 * u, 16 * t + 2 * u + 1]
        )
    layout = connector._group_layouts[1]
    layout.layer_token_bytes = (256, 130)
    layout.layer_slot_factors = (1, 2)
    caches = [
        (
            torch.arange(blocks * 128 * 128)
            .to(torch.bfloat16)
            .reshape(blocks, 128, 1, 128),
        ),
        (
            torch.arange(2 * blocks * 128 * 128)
            .to(torch.int8)
            .reshape(2 * blocks, 128, 1, 128),
            torch.arange(2 * blocks * 128)
            .to(torch.float16)
            .reshape(2 * blocks, 128, 1, 1),
        ),
    ]
    source_slots = torch.tensor([126, 127, 128, 255, 256, 500, 511, 512, 513])

    def read(pages):
        ptrs, sizes, _ = pages
        return [
            b"".join(ctypes.string_at(p, n) for p, n in zip(ps, ns, strict=True))
            for ps, ns in zip(ptrs, sizes, strict=True)
        ]

    # Different P/D HBM layouts and block IDs; canonical token packet is unchanged.
    packets = read(
        connector.plan_direct_page_sources(
            caches, source_slots, [0, 5], [5, 9], 1, layerwise
        )
    )
    dst = [
        (torch.full((blocks, 128, 1, 128), 42, dtype=torch.bfloat16),),
        (
            torch.full((blocks, 128, 1, 128), 42, dtype=torch.int8),
            torch.full((blocks, 128, 1, 1), 42, dtype=torch.float16),
        ),
    ]
    slots = torch.cat(
        [torch.arange(b * 128 + 126, b * 128 + 129) for b in (23, 47, 50)]
    )
    layout.layer_slot_factors = (1, 1)
    layout.block_map_cpu = mapping
    dest = connector.plan_direct_page_destinations(
        dst, slots, [0, 5], [5, 9], 1, layerwise
    )
    assert dest is not None
    ptrs, sizes, owners = dest
    assert {id(x) for x in owners} == {id(x) for planes in dst for x in planes}
    for packet, ps, ns in zip(packets, ptrs, sizes, strict=True):
        offset = 0
        for ptr, size in zip(ps, ns, strict=True):
            ctypes.memmove(ptr, packet[offset : offset + size], size)
            offset += size
        assert offset == len(packet)
    assert (
        read(
            connector.plan_direct_page_sources(dst, slots, [0, 5], [5, 9], 1, layerwise)
        )
        == packets
    )
    for quantized, planes in enumerate(dst):
        selected = mapping[slots // 128] * 128 + slots % 128 if quantized else slots
        unused = torch.ones(blocks * 128, dtype=torch.bool)
        unused[selected] = False
        for plane in planes:
            assert plane.flatten(0, 1)[unused].eq(42).all()


@pytest.mark.parametrize("layerwise", [False, True])
@pytest.mark.parametrize(
    "map_format", ["coefficients", "legacy_dense", "shared_template"]
)
def test_resident_borrowed_pages_restore_dense_wire_bytes(
    connector, layerwise, map_format, monkeypatch
):
    # Load just the native-page CPU planner, without importing the NPU runtime.
    import importlib.util
    import sys

    name = "lmcache_ascend.v1.npu_connector.resident_indexer"
    path = (
        Path(__file__).parents[2]
        / "lmcache_ascend/v1/npu_connector/resident_indexer.py"
    )
    spec = importlib.util.spec_from_file_location(name, path)
    planner = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, planner)
    spec.loader.exec_module(planner)
    layout = connector._group_layouts[1]
    layout.layer_token_bytes = (130, 256)
    layout.layer_slot_factors = (1, 1)
    fields = ((((0, 4), (1, 4)), ((0, 8), (3, 8))), (((0, 3), (1, 3)),))
    layout.resident_addressing = SimpleNamespace(logical_blocks=6, layers=fields)
    template = torch.tensor([*fields[0], *fields[1]], dtype=torch.int64)
    if map_format != "coefficients":
        table = template
        if map_format == "legacy_dense":
            logical = torch.arange(6)
            entries = template[:, logical % 2]
            table = (entries[:, :, 0] + logical // 2 * entries[:, :, 1]).int()
        layout.resident_addressing.lookup = SimpleNamespace(
            host=table, on_device=lambda _: table
        )
    native_map, layout.resident_maps_cpu, layout.resident_plane_indices = (
        planner.bind_resident_maps(layout.resident_addressing, "cpu")
    )
    assert torch.equal(native_map, template)
    if map_format == "shared_template":
        assert native_map is table
    shapes = ((10, 128, torch.int8), (20, 1, torch.float16), (8, 128, torch.bfloat16))
    planes = [
        torch.full((pages, 128, 1, dim), 42, dtype=dtype)
        for pages, dim, dtype in shapes
    ]
    caches = [(planes[0], planes[1]), (planes[2],)]
    # Cross both a consecutive child run and a parent boundary, with partial pages.
    slots = torch.cat(
        (torch.arange(2 * 128 + 126, 5 * 128 + 8), torch.tensor([5 * 128 + 53]))
    )
    inputs = [
        torch.arange(len(slots) * dim).reshape(len(slots), 1, dim).to(dtype)
        for _, dim, dtype in shapes
    ]
    packets = [t.contiguous().view(torch.uint8).numpy().tobytes() for t in inputs]
    packets = (
        [packets[0] + packets[1], packets[2]] if layerwise else [b"".join(packets)]
    )
    destinations = connector.plan_direct_page_destinations(
        caches, slots, [0], [len(slots)], 1, layerwise
    )
    assert destinations is not None, connector._direct_page_plan_rejections
    for packet, pointers, sizes in zip(packets, *destinations[:2], strict=True):
        start = 0
        for pointer, size in zip(pointers, sizes, strict=True):
            ctypes.memmove(pointer, packet[start : start + size], size)
            start += size
        assert start == len(packet)
    for plane, values, coefficients in zip(
        planes, inputs, (*fields[0], *fields[1]), strict=True
    ):
        expected = torch.full_like(plane, 42)
        for row, slot in enumerate(slots.tolist()):
            page, token = divmod(slot, 128)
            parent, child = divmod(page, 2)
            base, stride = coefficients[child]
            expected[base + stride * parent, token] = values[row]
        assert torch.equal(expected, plane)
    sources = connector.plan_direct_page_sources(
        caches, slots, [0], [len(slots)], 1, layerwise
    )
    assert sources is not None, connector._direct_page_plan_rejections
    assert [
        b"".join(ctypes.string_at(p, n) for p, n in zip(ps, ns, strict=True))
        for ps, ns in zip(*sources[:2], strict=True)
    ] == packets
