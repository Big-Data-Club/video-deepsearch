"""Video Deepsearch v1.0 Always-INT8 Engine and Stage-1/2 Scene Cutter."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from video_search.v1.cutter import (
    active_frames_for_clip,
    cut_span_v1,
    cut_visual_span_v1,
    has_real_visual_motion,
    make_hires_motion_strip,
)

if TYPE_CHECKING:
    from video_search.v1.int8_engine import (
        Gemma2Int8Embedder,
        Kev4BInt8,
        QwenVLRerankerInt8,
        UnifiedInt8Stack,
    )
    from video_search.v1.triton_int8_ops import (
        TritonINT8Linear,
        bind_triton_fla_kernels,
        supports_int8_tensor_cores,
    )

__all__ = [
    "Gemma2Int8Embedder",
    "Kev4BInt8",
    "QwenVLRerankerInt8",
    "TritonINT8Linear",
    "UnifiedInt8Stack",
    "active_frames_for_clip",
    "bind_triton_fla_kernels",
    "cut_span_v1",
    "cut_visual_span_v1",
    "has_real_visual_motion",
    "make_hires_motion_strip",
    "supports_int8_tensor_cores",
]

_ENGINE_ATTRS = {"Gemma2Int8Embedder", "Kev4BInt8", "QwenVLRerankerInt8", "UnifiedInt8Stack"}
_OPS_ATTRS = {"TritonINT8Linear", "bind_triton_fla_kernels", "supports_int8_tensor_cores"}


def __getattr__(name: str) -> Any:
    if name in _ENGINE_ATTRS:
        from video_search.v1 import int8_engine

        return getattr(int8_engine, name)
    if name in _OPS_ATTRS:
        from video_search.v1 import triton_int8_ops

        return getattr(triton_int8_ops, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
