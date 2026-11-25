"""GPU-portable Always-INT8 Linear (`TritonINT8Linear`) and Triton FLA Gated-DeltaNet binder.

Uses fused Triton per-row activation quantization + `torch._int_mm` INT8 Tensor Cores + fused
Triton dequant/bias epilogue whenever Triton and an `sm_80+` CUDA GPU (Ampere, Ada, Hopper,
Blackwell) are available (`M > 16`, the hardware minimum of `torch._int_mm`), with automatic
portable dequant fallback (`F.linear`) on older GPUs, MPS, CPU, or tiny single-token shapes.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
_LOCAL_TRITON_PKGS = ROOT / ".venv-v1-pkgs"
if _LOCAL_TRITON_PKGS.is_dir() and str(_LOCAL_TRITON_PKGS) not in sys.path:
    sys.path.insert(0, str(_LOCAL_TRITON_PKGS))

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    # On Windows, ensure Triton's bundled 64-bit TCC compiler is preferred over 32-bit MinGW gcc on PATH.
    _tcc = Path(triton.__file__).resolve().parent / "runtime" / "tcc" / "tcc.exe"
    if _tcc.is_file() and "CC" not in os.environ:
        os.environ["CC"] = str(_tcc)

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def supports_int8_tensor_cores(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) >= (8, 0)


def bind_triton_fla_kernels() -> bool:
    """Bind fused Triton `fla` kernels for Qwen3.5 Gated-DeltaNet layers when `fla` + `triton` exist."""
    if not HAS_TRITON or not torch.cuda.is_available():
        return False
    try:
        try:
            from fla.modules.conv import causal_conv1d as _fla_causal_conv1d
        except ImportError:
            from fla.modules.convolution import causal_conv1d as _fla_causal_conv1d
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdr
        from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule as _fla_rec_gdr
    except ImportError:
        return False

    def _triton_causal_conv1d_fn(
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: str | None = None,
        **kwargs,
    ) -> torch.Tensor:
        x_blc = hidden_states.transpose(1, 2).contiguous()
        out_blc, _ = _fla_causal_conv1d(
            x=x_blc,
            weight=weight,
            bias=bias,
            activation=activation,
            backend="triton",
        )
        return out_blc.transpose(1, 2)

    if "causal_conv1d" not in sys.modules:
        _cc_mod = types.ModuleType("causal_conv1d")
        _cc_mod.__version__ = "1.5.0"
        _cc_mod.causal_conv1d_fn = _triton_causal_conv1d_fn
        _cc_mod.causal_conv1d_update = None
        sys.modules["causal_conv1d"] = _cc_mod

    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as _mq

        _mq.causal_conv1d_fn = _triton_causal_conv1d_fn
        _mq.torch_chunk_gated_delta_rule = _fla_chunk_gdr
        _mq.torch_recurrent_gated_delta_rule = _fla_rec_gdr
        return True
    except ImportError:
        return False


if HAS_TRITON:

    @triton.jit
    def _quant_per_row_kernel(
        x_ptr,
        xq_ptr,
        scale_ptr,
        M,
        K,
        stride_xm,
        stride_xqm,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_max = 0.0
        for ko in range(0, K, BLOCK_K):
            cols = ko + tl.arange(0, BLOCK_K)
            mask = cols < K
            x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            row_max = tl.maximum(row_max, tl.max(tl.abs(x), axis=0))
        scale = tl.maximum(row_max, 1e-8) / 127.0
        inv_scale = 1.0 / scale
        tl.store(scale_ptr + row, scale)
        for ko in range(0, K, BLOCK_K):
            cols = ko + tl.arange(0, BLOCK_K)
            mask = cols < K
            x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            q = tl.extra.cuda.libdevice.rint(x * inv_scale)
            q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
            tl.store(xq_ptr + row * stride_xqm + cols, q, mask=mask)

    @triton.jit
    def _dequant_epilogue_kernel(
        i32_ptr,
        x_scale_ptr,
        w_scale_ptr,
        bias_ptr,
        out_ptr,
        M,
        N,
        stride_im,
        stride_om,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        nb = tl.program_id(1)
        cols = nb * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = cols < N
        acc = tl.load(i32_ptr + row * stride_im + cols, mask=mask, other=0).to(tl.float32)
        xs = tl.load(x_scale_ptr + row).to(tl.float32)
        ws = tl.load(w_scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        val = acc * (xs * ws)
        if HAS_BIAS:
            b = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            val = val + b
        tl.store(out_ptr + row * stride_om + cols, val.to(tl.bfloat16), mask=mask)


class TritonINT8Linear(nn.Module):
    """Saved-INT8 Linear layer (`w_q` int8 + `w_scale` fp32) portable across all GPUs and CPUs."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool = False,
        device: str | torch.device = "meta",
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self._block_k = min(2048, triton.next_power_of_2(self.in_features)) if HAS_TRITON else 1024
        self._w8a8_ok: bool | None = None
        self.register_buffer("w_q", torch.empty((self.out_features, self.in_features), dtype=torch.int8, device=device))
        self.register_buffer("w_scale", torch.empty((self.out_features,), dtype=torch.float32, device=device))
        if has_bias:
            self.bias = nn.Parameter(
                torch.empty((self.out_features,), dtype=torch.bfloat16, device=device), requires_grad=False
            )
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        orig_dtype = x.dtype
        x2d = x.contiguous().view(-1, self.in_features)
        M = x2d.shape[0]
        if self._w8a8_ok is None:
            self._w8a8_ok = HAS_TRITON and supports_int8_tensor_cores(x.device)
        if self._w8a8_ok and M > 16:
            x_q = torch.empty((M, self.in_features), dtype=torch.int8, device=x.device)
            x_scale = torch.empty((M,), dtype=torch.float32, device=x.device)
            _quant_per_row_kernel[(M,)](
                x2d,
                x_q,
                x_scale,
                M,
                self.in_features,
                x2d.stride(0),
                x_q.stride(0),
                BLOCK_K=self._block_k,
                num_warps=4,
            )
            out_i32 = torch._int_mm(x_q, self.w_q.t())
            out = torch.empty((M, self.out_features), dtype=torch.bfloat16, device=x.device)
            grid_n = triton.cdiv(self.out_features, 256)
            _dequant_epilogue_kernel[(M, grid_n)](
                out_i32,
                x_scale,
                self.w_scale,
                self.bias if self.bias is not None else self.w_scale,
                out,
                M,
                self.out_features,
                out_i32.stride(0),
                out.stride(0),
                HAS_BIAS=(self.bias is not None),
                BLOCK_N=256,
                num_warps=4,
            )
            return out.to(orig_dtype).view(*orig_shape, self.out_features)

        w_bf = self.w_q.to(orig_dtype) * self.w_scale.to(orig_dtype).unsqueeze(1)
        return F.linear(x, w_bf, self.bias)


def get_submodule_and_attr(root: nn.Module, full_key: str) -> tuple[nn.Module, str]:
    parts = full_key.split(".")
    cur = root
    for p in parts[:-1]:
        cur = getattr(cur, p)
    return cur, parts[-1]
