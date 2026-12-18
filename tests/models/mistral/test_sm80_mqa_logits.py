# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone parity tests for the SM80/SM89 Triton FP8 MQA logits fallback."""

from __future__ import annotations

import importlib.util
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
NVIDIA_DIR = "vllm/models/mistral/mistral_large5/nvidia"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 8,
    reason="SM80/SM89 fallback test requires an Ampere/Ada CUDA device",
)


def _stub(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__path__ = []
    return mod


def _load(module_name: str, rel_path: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def _sys_modules(overrides: dict[str, types.ModuleType]):
    saved = {name: sys.modules.get(name) for name in overrides}
    sys.modules.update(overrides)
    try:
        yield
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


@pytest.fixture(scope="module")
def mqa():
    import triton
    import triton.language as tl

    triton_utils = _stub("vllm.triton_utils")
    triton_utils.tl = tl
    triton_utils.triton = triton

    cap = torch.cuda.get_device_capability()
    platforms = _stub("vllm.platforms")
    platforms.current_platform = types.SimpleNamespace(
        has_device_capability=lambda c: (
            cap >= ((c // 10, c % 10) if isinstance(c, int) else c)
        )
    )
    emul_name = "vllm.models.mistral.mistral_large5.nvidia.fp8_e4m3fn_emul"
    overrides = {
        "vllm": _stub("vllm"),
        "vllm.triton_utils": triton_utils,
        "vllm.platforms": platforms,
        "vllm.models": _stub("vllm.models"),
        "vllm.models.mistral": _stub("vllm.models.mistral"),
        "vllm.models.mistral.mistral_large5": _stub(
            "vllm.models.mistral.mistral_large5"
        ),
        "vllm.models.mistral.mistral_large5.nvidia": _stub(
            "vllm.models.mistral.mistral_large5.nvidia"
        ),
    }
    with _sys_modules(overrides):
        _load(emul_name, f"{NVIDIA_DIR}/fp8_e4m3fn_emul.py")
        yield _load(
            "vllm.models.mistral.mistral_large5.nvidia.sm80_mqa_logits",
            f"{NVIDIA_DIR}/sm80_mqa_logits.py",
        )
        sys.modules.pop(emul_name, None)
        sys.modules.pop(
            "vllm.models.mistral.mistral_large5.nvidia.sm80_mqa_logits", None
        )


def _reference(q, k, k_scale, w):
    scores = torch.einsum("mhd,nd->mhn", q.float(), k.float()).relu()
    return (scores * w[:, :, None]).sum(dim=1) * k_scale[None, :]


def _inputs(m=17, n=130, h=32, d=128):
    torch.manual_seed(42)
    q = (torch.randn(m, h, d, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    k = (torch.randn(n, d, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    k_scale = torch.rand(n, device="cuda") + 0.1
    w = torch.randn(m, h, device="cuda")
    return q, k, k_scale, w


def test_prefill_mqa_logits_matches_fp32_reference(mqa):
    q, k, k_scale, w = _inputs()
    m, n = q.shape[0], k.shape[0]
    ks = torch.zeros(m, dtype=torch.int32, device="cuda")
    ke = torch.tensor(
        [min(n, (i + 1) * 7) for i in range(m)], dtype=torch.int32, device="cuda"
    )
    got = mqa.sm80_fp8_mqa_logits((q, None), (k, k_scale), w, ks, ke, n)
    ref = _reference(q, k, k_scale, w)
    for i in range(m):
        length = int(ke[i])
        torch.testing.assert_close(
            got[i, :length], ref[i, :length], atol=1e-4, rtol=1e-4
        )
        assert torch.isneginf(got[i, length:]).all()


def test_prefill_mqa_logits_honors_row_start_offsets(mqa):
    q, k, k_scale, w = _inputs(m=5, n=96)
    ks = torch.tensor([0, 3, 10, 40, 64], dtype=torch.int32, device="cuda")
    ke = torch.tensor([20, 50, 70, 96, 96], dtype=torch.int32, device="cuda")
    max_len = int((ke - ks).max())
    got = mqa.sm80_fp8_mqa_logits((q, None), (k, k_scale), w, ks, ke, max_len)
    ref = _reference(q, k, k_scale, w)
    for i in range(q.shape[0]):
        s, e = int(ks[i]), int(ke[i])
        torch.testing.assert_close(got[i, : e - s], ref[i, s:e], atol=1e-4, rtol=1e-4)


def test_paged_decode_mqa_logits_matches_reference(mqa):
    q, k, k_scale, w = _inputs()
    h, d = q.shape[1], q.shape[2]
    b, next_n, block_size, num_blocks = 3, 2, 64, 16
    kv = torch.zeros((num_blocks, block_size, d + 4), dtype=torch.uint8, device="cuda")
    block_tables = torch.tensor(
        [[2, 5, 0], [1, 7, 3], [4, 6, 8]], dtype=torch.int32, device="cuda"
    )
    ctx = torch.tensor(
        [[40, 41], [129, 130], [70, 71]], dtype=torch.int32, device="cuda"
    )
    for r in range(b):
        for j in range(130):
            blk, off = int(block_tables[r, j // block_size]), j % block_size
            flat = kv[blk].reshape(-1)
            flat[off * d : (off + 1) * d] = k[j].view(torch.uint8)
            flat.view(torch.float32)[block_size * d // 4 + off] = k_scale[j]
    q4 = q[: b * next_n].reshape(b, next_n, h, d)
    got = mqa.sm80_fp8_paged_mqa_logits(
        (q4, None),
        kv.unsqueeze(2),
        w[: b * next_n],
        ctx,
        block_tables,
        torch.zeros((2, 2), dtype=torch.int32, device="cuda"),
        140,
    )
    ref = _reference(q, k, k_scale, w)
    for r in range(b):
        for s in range(next_n):
            row, length = r * next_n + s, int(ctx[r, s])
            torch.testing.assert_close(
                got[row, :length], ref[row, :length], atol=1e-4, rtol=1e-4
            )
            assert torch.isneginf(got[row, length:]).all()


def test_prefill_mqa_logits_cudagraph_replay_bit_exact(mqa):
    q, k, k_scale, w = _inputs(m=8, n=64)
    ks = torch.zeros(8, dtype=torch.int32, device="cuda")
    ke = torch.full((8,), 64, dtype=torch.int32, device="cuda")
    eager = mqa.sm80_fp8_mqa_logits((q, None), (k, k_scale), w, ks, ke, 64)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        mqa.sm80_fp8_mqa_logits((q, None), (k, k_scale), w, ks, ke, 64)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = mqa.sm80_fp8_mqa_logits((q, None), (k, k_scale), w, ks, ke, 64)
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(out, eager)
