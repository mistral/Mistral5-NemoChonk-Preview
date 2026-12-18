# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone unit tests for SM80/SM89 routing and bitwise E4M3FN emulation."""

from __future__ import annotations

import importlib.util
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_stub_module(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__path__ = []
    return mod


def _load_file_module(module_name: str, rel_path: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def _temporary_sys_modules(overrides: dict[str, types.ModuleType]):
    saved: dict[str, types.ModuleType | None] = {}
    for name, mod in overrides.items():
        saved[name] = sys.modules.get(name)
        sys.modules[name] = mod
    try:
        yield
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


def _build_routing_stubs() -> dict[str, types.ModuleType]:
    """Minimal vLLM stubs for standalone execution without full vLLM deps."""

    class _DummyBase:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        @classmethod
        def __class_getitem__(cls, _item):
            return cls

    class _RoutedExperts(torch.nn.Module):
        def __init__(self, moe_config=None):
            super().__init__()
            self.moe_config = moe_config

    class _ModelOptMxFp8Config:
        def __init__(self, *args, **kwargs):
            pass

        def is_layer_excluded(self, prefix: str) -> bool:
            return False

        def get_quant_method(self, layer, prefix: str):
            return ("super_quant_method", layer, prefix)

        @classmethod
        def from_config(cls, config):
            return cls()

        @classmethod
        def _extract_modelopt_quant_algo(cls, hf_quant_cfg):
            return (hf_quant_cfg.get("quantization") or {}).get("quant_algo")

    class _AttrStubModule(types.ModuleType):
        def __getattr__(self, item: str):
            if item.startswith("__") and item.endswith("__"):
                raise AttributeError(item)
            return _DummyBase

    stubs: dict[str, types.ModuleType] = {}

    def ensure_pkg(dotted: str) -> types.ModuleType:
        parts = dotted.split(".")
        for i in range(1, len(parts) + 1):
            sub = ".".join(parts[:i])
            if sub not in stubs:
                mod = _AttrStubModule(sub)
                mod.__path__ = []
                stubs[sub] = mod
                if i > 1:
                    parent = ".".join(parts[: i - 1])
                    setattr(stubs[parent], parts[i - 1], mod)
        return stubs[dotted]

    for dotted in (
        "vllm",
        "vllm.envs",
        "vllm.config",
        "vllm.config.kernel",
        "vllm.config.quantization",
        "vllm.logger",
        "vllm.platforms",
        "vllm.utils",
        "vllm.utils.import_utils",
        "vllm.utils.math_utils",
        "vllm.model_executor",
        "vllm.model_executor.utils",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.linear",
        "vllm.model_executor.layers.vocab_parallel_embedding",
        "vllm.model_executor.layers.fused_moe",
        "vllm.model_executor.layers.fused_moe.activation",
        "vllm.model_executor.layers.fused_moe.all2all_utils",
        "vllm.model_executor.layers.fused_moe.config",
        "vllm.model_executor.layers.fused_moe.modular_kernel",
        "vllm.model_executor.layers.fused_moe.oracle",
        "vllm.model_executor.layers.fused_moe.oracle.base",
        "vllm.model_executor.layers.fused_moe.oracle.mxfp4",
        "vllm.model_executor.layers.quantization",
        "vllm.model_executor.layers.quantization.base_config",
        "vllm.model_executor.layers.quantization.modelopt",
        "vllm.model_executor.layers.quantization.mxfp4",
        "vllm.model_executor.layers.quantization.online",
        "vllm.model_executor.layers.quantization.online.moe_base",
        "vllm.model_executor.layers.quantization.online.mxfp4",
        "vllm.model_executor.layers.quantization.utils",
        "vllm.model_executor.layers.quantization.utils.humming",
        "vllm.model_executor.layers.quantization.utils.mxfp4_utils",
        "vllm.model_executor.layers.quantization.utils.ocp_mx_utils",
        "vllm.model_executor.layers.quantization.utils.quant_utils",
        "vllm.model_executor.layers.quantization.utils.w8a8_utils",
        "vllm.model_executor.model_loader",
        "vllm.model_executor.model_loader.reload",
        "vllm.model_executor.model_loader.reload.layerwise",
        "vllm.models",
        "vllm.models.mistral",
        "vllm.models.mistral.mistral_large5",
        "vllm.models.mistral.mistral_large5.nvidia",
        "vllm.models.mistral.mistral_large5.nvidia.flashinfer_cutedsl_mxfp4_moe",
    ):
        ensure_pkg(dotted)

    stubs["vllm.envs"].VLLM_HUMMING_INPUT_QUANT_CONFIG = None  # type: ignore[attr-defined]
    stubs["vllm.envs"].VLLM_STRICT_QUANT_SCHEME = False  # type: ignore[attr-defined]
    stubs["vllm"].envs = stubs["vllm.envs"]  # type: ignore[attr-defined]
    stubs["vllm.logger"].init_logger = lambda _name: types.SimpleNamespace(  # type: ignore[attr-defined]
        info_once=lambda *a, **k: None,
        warning_once=lambda *a, **k: None,
        error=lambda *a, **k: None,
    )
    stubs["vllm.platforms"].current_platform = types.SimpleNamespace(  # type: ignore[attr-defined]
        device_name="stub-gpu",
        has_device_capability=lambda cap, device_id=0: False,
        is_device_capability=lambda cap, device_id=0: False,
        is_device_capability_family=lambda fam, device_id=0: False,
    )
    stubs["vllm.utils.import_utils"].get_triton_kernels_version = lambda: None  # type: ignore[attr-defined]
    stubs["vllm.utils.math_utils"].round_up = lambda x, y: ((x + y - 1) // y) * y  # type: ignore[attr-defined]
    stubs["vllm.model_executor.layers.fused_moe"].RoutedExperts = _RoutedExperts  # type: ignore[attr-defined]
    stubs["vllm.model_executor.layers.quantization.modelopt"].ModelOptMxFp8Config = (  # type: ignore[attr-defined]
        _ModelOptMxFp8Config
    )
    qutils = stubs["vllm.model_executor.layers.quantization.utils.quant_utils"]
    qutils.QuantKey = object  # type: ignore[attr-defined]
    qutils.kMxfp4Static = "kMxfp4Static"  # type: ignore[attr-defined]
    qutils.kMxfp4Dynamic = "kMxfp4Dynamic"  # type: ignore[attr-defined]
    qutils.kMxfp8Dynamic = "kMxfp8Dynamic"  # type: ignore[attr-defined]
    qutils.kFp8Dynamic128Sym = "kFp8Dynamic128Sym"  # type: ignore[attr-defined]
    qutils.kFp8StaticTensorSym = "kFp8StaticTensorSym"  # type: ignore[attr-defined]
    stubs[
        "vllm.model_executor.layers.quantization.utils.ocp_mx_utils"
    ].OCP_MX_BLOCK_SIZE = 32  # type: ignore[attr-defined]
    return stubs


def _load_routing_modules():
    try:
        from vllm.model_executor.layers.fused_moe import RoutedExperts
        from vllm.model_executor.layers.fused_moe.oracle import mxfp4 as oracle_mxfp4
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kMxfp8Dynamic,
        )
        from vllm.models.mistral.mistral_large5.nvidia import (
            mxfp4_routed_experts as ml5_mxfp4,
        )

        return ml5_mxfp4, oracle_mxfp4, RoutedExperts, kMxfp8Dynamic
    except ImportError:
        pass

    stubs = _build_routing_stubs()
    with _temporary_sys_modules(stubs):
        oracle_mxfp4 = _load_file_module(
            "_standalone_oracle_mxfp4",
            "vllm/model_executor/layers/fused_moe/oracle/mxfp4.py",
        )
        stubs["vllm.model_executor.layers.fused_moe.oracle.mxfp4"] = oracle_mxfp4
        ml5_mxfp4 = _load_file_module(
            "_standalone_ml5_mxfp4_routed_experts",
            "vllm/models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py",
        )
        routed_experts_cls = stubs["vllm.model_executor.layers.fused_moe"].RoutedExperts
        kmxfp8_dynamic = stubs[
            "vllm.model_executor.layers.quantization.utils.quant_utils"
        ].kMxfp8Dynamic
        return ml5_mxfp4, oracle_mxfp4, routed_experts_cls, kmxfp8_dynamic


def _load_triton_emul_modules():
    try:
        from vllm.models.mistral.mistral_large5.nvidia import (
            fp8_e4m3fn_emul,
            sparse_mqa_fp8_cache,
        )

        return fp8_e4m3fn_emul, sparse_mqa_fp8_cache
    except ImportError:
        pass

    import triton
    import triton.language as tl

    stubs: dict[str, types.ModuleType] = {}
    for dotted in (
        "vllm",
        "vllm.platforms",
        "vllm.triton_utils",
        "vllm.models",
        "vllm.models.mistral",
        "vllm.models.mistral.mistral_large5",
        "vllm.models.mistral.mistral_large5.nvidia",
    ):
        stubs[dotted] = _make_stub_module(dotted)

    stubs["vllm.triton_utils"].tl = tl  # type: ignore[attr-defined]
    stubs["vllm.triton_utils"].triton = triton  # type: ignore[attr-defined]
    stubs["vllm.platforms"].current_platform = types.SimpleNamespace(  # type: ignore[attr-defined]
        has_device_capability=lambda cap, device_id=0: (
            cap <= (8, 9) if isinstance(cap, tuple) else cap <= 89
        ),
    )

    with _temporary_sys_modules(stubs):
        emul_mod = _load_file_module(
            "vllm.models.mistral.mistral_large5.nvidia.fp8_e4m3fn_emul",
            "vllm/models/mistral/mistral_large5/nvidia/fp8_e4m3fn_emul.py",
        )
        stubs["vllm.models.mistral.mistral_large5.nvidia.fp8_e4m3fn_emul"] = emul_mod
        cache_mod = _load_file_module(
            "vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_fp8_cache",
            "vllm/models/mistral/mistral_large5/nvidia/sparse_mqa_fp8_cache.py",
        )
        return emul_mod, cache_mod


def _fake_platform(major: int, minor: int):
    cap_int = major * 10 + minor

    def has_cap(cap, device_id: int = 0) -> bool:
        if isinstance(cap, tuple):
            return (major, minor) >= cap
        return cap_int >= cap

    def is_cap(cap, device_id: int = 0) -> bool:
        if isinstance(cap, tuple):
            return (major, minor) == cap
        return cap_int == cap

    def is_fam(fam: int, device_id: int = 0) -> bool:
        return (fam // 10) == major

    return types.SimpleNamespace(
        device_name=f"SM{major}{minor}",
        has_device_capability=has_cap,
        is_device_capability=is_cap,
        is_device_capability_family=is_fam,
    )


def test_min_capability_and_sm80_sm89_quant_method_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ml5_mxfp4, _, routed_experts_cls, _ = _load_routing_modules()
    cfg_cls = ml5_mxfp4.MistralModelOptMxfp4Mxfp8RoutedExpertsConfig
    assert cfg_cls.get_min_capability() == 80

    # Replace MoE method constructors with lightweight sentinels so routing is
    # verified purely on CPU without initializing GPU kernels.
    monkeypatch.setattr(
        ml5_mxfp4,
        "Mxfp4MoEMethod",
        lambda *, moe: ("Mxfp4MoEMethod", moe),
    )
    monkeypatch.setattr(
        ml5_mxfp4,
        "MistralHopperOnlineMxfp4MoEMethod",
        lambda *, moe: ("MistralHopperOnlineMxfp4MoEMethod", moe),
    )
    monkeypatch.setattr(
        ml5_mxfp4,
        "MistralMxfp4Mxfp8BF16MoEMethod",
        lambda *, moe, packed=False: ("MistralMxfp4Mxfp8BF16MoEMethod", moe, packed),
    )

    class _FakeRoutedLayer(routed_experts_cls):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.moe_config = "fake_moe_cfg"

    layer = _FakeRoutedLayer()

    def _make_cfg(packed: bool):
        cfg = cfg_cls(
            is_checkpoint_mxfp8_serialized=True,
            kv_cache_quant_algo=None,
            exclude_modules=[],
        )
        cfg.packed_routed_experts = packed
        return cfg

    for major, minor in ((8, 0), (8, 9)):
        monkeypatch.setattr(ml5_mxfp4, "current_platform", _fake_platform(major, minor))
        cfg_online = _make_cfg(packed=False)
        assert cfg_online.get_quant_method(layer, "model.layers.0.mlp.experts") == (
            "MistralHopperOnlineMxfp4MoEMethod",
            "fake_moe_cfg",
        )

        cfg_packed = _make_cfg(packed=True)
        assert cfg_packed.get_quant_method(layer, "model.layers.0.mlp.experts") == (
            "Mxfp4MoEMethod",
            "fake_moe_cfg",
        )

    # Blackwell (SM100) continues routing to CuTe-DSL MistralMxfp4Mxfp8BF16MoEMethod.
    monkeypatch.setattr(ml5_mxfp4, "current_platform", _fake_platform(10, 0))
    cfg_sm100 = _make_cfg(packed=True)
    assert cfg_sm100.get_quant_method(layer, "model.layers.0.mlp.experts") == (
        "MistralMxfp4Mxfp8BF16MoEMethod",
        "fake_moe_cfg",
        True,
    )


def test_humming_lacks_mxfp8_activation_on_sm80_family(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, oracle_mxfp4, _, kmxfp8_dynamic = _load_routing_modules()
    monkeypatch.setattr(oracle_mxfp4.envs, "VLLM_HUMMING_INPUT_QUANT_CONFIG", None)

    for major, minor in ((8, 0), (8, 9)):
        monkeypatch.setattr(
            oracle_mxfp4, "current_platform", _fake_platform(major, minor)
        )
        assert oracle_mxfp4._humming_lacks_activation(kmxfp8_dynamic, False) is True

    # Hopper (SM90) keeps existing behavior: False without override, True with override.
    monkeypatch.setattr(oracle_mxfp4, "current_platform", _fake_platform(9, 0))
    assert oracle_mxfp4._humming_lacks_activation(kmxfp8_dynamic, False) is False
    assert oracle_mxfp4._humming_lacks_activation(kmxfp8_dynamic, True) is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_e4m3fn_u8_to_f32_and_f32_to_e4m3fn_u8_bit_exact() -> None:
    import triton
    import triton.language as tl

    emul, _ = _load_triton_emul_modules()
    e4m3fn_u8_to_f32 = emul.e4m3fn_u8_to_f32
    f32_to_e4m3fn_u8 = emul.f32_to_e4m3fn_u8

    @triton.jit
    def _decode_kernel(in_ptr, out_f32_ptr, out_f16_ptr, out_bf16_ptr, n):
        idx = tl.program_id(0) * 256 + tl.arange(0, 256)
        mask = idx < n
        u = tl.load(in_ptr + idx, mask=mask, other=0)
        f = e4m3fn_u8_to_f32(u)
        tl.store(out_f32_ptr + idx, f, mask=mask)
        tl.store(out_f16_ptr + idx, f.to(tl.float16), mask=mask)
        tl.store(out_bf16_ptr + idx, f.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _encode_kernel(in_ptr, out_u8_ptr, n):
        idx = tl.program_id(0) * 256 + tl.arange(0, 256)
        mask = idx < n
        x = tl.load(in_ptr + idx, mask=mask, other=0.0)
        q = f32_to_e4m3fn_u8(x)
        tl.store(out_u8_ptr + idx, q, mask=mask)

    # 1. Exhaustive 256/256 decode parity across FP32, FP16, BF16.
    u_all = torch.arange(256, dtype=torch.uint8, device="cuda")
    out_f32 = torch.empty(256, dtype=torch.float32, device="cuda")
    out_f16 = torch.empty(256, dtype=torch.float16, device="cuda")
    out_bf16 = torch.empty(256, dtype=torch.bfloat16, device="cuda")
    _decode_kernel[(1,)](u_all, out_f32, out_f16, out_bf16, 256)

    ref_fp8 = u_all.view(torch.float8_e4m3fn)
    assert torch.equal(
        out_f32.view(torch.uint32), ref_fp8.to(torch.float32).view(torch.uint32)
    )
    assert torch.equal(
        out_f16.view(torch.uint16), ref_fp8.to(torch.float16).view(torch.uint16)
    )
    assert torch.equal(
        out_bf16.view(torch.uint16), ref_fp8.to(torch.bfloat16).view(torch.uint16)
    )
    assert out_f32[0x00].view(torch.uint32).item() == 0x00000000
    assert out_f32[0x80].view(torch.uint32).item() == 0x80000000
    assert out_f32[0x7E].item() == 448.0
    assert out_f32[0xFE].item() == -448.0
    assert torch.isnan(out_f32[0x7F]) and torch.isnan(out_f32[0xFF])

    # 2. Comprehensive encode parity: all representables, tie-to-even midpoints,
    # subnormals, overflow saturation, signed zeros, NaNs, and random values.
    rep_vals = ref_fp8.to(torch.float32)
    pos_rep = u_all[:0x7F].view(torch.float8_e4m3fn).to(torch.float32).cpu().tolist()
    mid_vals: list[float] = []
    for a, b in zip(pos_rep[:-1], pos_rep[1:]):
        mid = 0.5 * (a + b)
        mid_vals.extend(
            [
                mid,
                -mid,
                mid * (1.0 - 1e-6),
                mid * (1.0 + 1e-6),
                -mid * (1.0 - 1e-6),
                -mid * (1.0 + 1e-6),
            ]
        )
    specials = [
        0.0,
        -0.0,
        2.0**-15,
        -(2.0**-15),
        2.0**-10,
        -(2.0**-10),
        2.0**-10 + 2.0**-20,
        -(2.0**-10 + 2.0**-20),
        448.0,
        -448.0,
        449.0,
        -449.0,
        464.0,
        -464.0,
        1e6,
        -1e6,
        float("nan"),
        -float("nan"),
    ]
    torch.manual_seed(0)
    rand_vals = torch.cat(
        [
            torch.randn(4096, device="cuda") * 50.0,
            torch.randn(4096, device="cuda") * 0.02,
        ]
    )
    x = torch.cat(
        [
            rep_vals,
            torch.tensor(mid_vals + specials, dtype=torch.float32, device="cuda"),
            rand_vals,
        ]
    ).contiguous()

    out_u8 = torch.empty(x.numel(), dtype=torch.uint8, device="cuda")
    _encode_kernel[(triton.cdiv(x.numel(), 256),)](x, out_u8, x.numel())

    ref_u8 = torch.clamp(x, -448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    finite_mask = torch.isfinite(x)
    assert torch.equal(out_u8[finite_mask], ref_u8[finite_mask])
    nan_mask = torch.isnan(x)
    assert ((out_u8[nan_mask] & 0x7F) == 0x7F).all()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason=(
        "SM89+ CUDA required to compare EMULATE_FP8=True vs native EMULATE_FP8=False"
    ),
)
def test_write_fp8_rows_kernel_emulate_vs_native_bit_exact() -> None:
    _, cache_mod = _load_triton_emul_modules()
    torch.manual_seed(2026)

    num_tokens = 16
    num_blocks = 2
    block_size = 16
    head_size = 256
    row_bytes = cache_mod.FP8_ROW_BYTES

    key = torch.randn((num_tokens, head_size), dtype=torch.bfloat16, device="cuda") * 4
    value = (
        torch.randn((num_tokens, head_size), dtype=torch.bfloat16, device="cuda") * 4
    )
    # Include an all-zero row and subnormal-scale values alongside normal rows.
    key[0].zero_()
    value[1].mul_(1e-4)

    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device="cuda")
    slot_mapping[3] = -1  # Padded slot must remain untouched.

    cache_native = torch.full(
        (num_blocks, block_size, row_bytes), 0xA5, dtype=torch.uint8, device="cuda"
    )
    cache_emul = cache_native.clone()

    for cache, emulate in ((cache_native, False), (cache_emul, True)):
        cache_mod._write_fp8_rows_kernel[(num_tokens,)](
            key,
            value,
            key.stride(0),
            value.stride(0),
            cache,
            cache.stride(0),
            slot_mapping,
            block_size,
            0.0,
            HEAD_SIZE=head_size,
            GROUP=128,
            ROW_BYTES=row_bytes,
            EMULATE_FP8=emulate,
            num_warps=1,
        )

    torch.accelerator.synchronize()
    assert torch.equal(cache_emul, cache_native)
    # Verify padded slot 3 was not overwritten.
    assert (cache_emul[0, 3] == 0xA5).all()
