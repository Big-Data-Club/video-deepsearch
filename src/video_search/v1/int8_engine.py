"""Unified 3-Model Resident Always-INT8 Engine for Video Deepsearch v1.0.

Loads all three pre-converted INT8 checkpoints (`models/int8/*`) directly onto CUDA via
0-byte `meta` skeletons (`0 MB` host RAM spike, `~7.90 GB` total resident VRAM):
  1. `Gemma2Int8Embedder` (`embeddinggemma-2-int8`, ~726 MB)
  2. `QwenVLRerankerInt8` (`qwen3-vl-reranker-2b-int8`, ~2.72 GB, resolution-grouped batching)
  3. `Kev4BInt8` (`kev-4b-int8`, ~4.63 GB, LoRA-folded + Triton FLA Gated-DeltaNet kernels)
"""
from __future__ import annotations

import copy
import gc
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from video_search.v1 import triton_int8_ops as ti8

# Bind Triton FLA kernels before importing Qwen3.5 modeling module.
ti8.bind_triton_fla_kernels()

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from sentence_transformers import SentenceTransformer
from sentence_transformers.base.modules.transformer import Transformer
from transformers import (
    AutoConfig,
    AutoModel,
    AutoProcessor,
    AutoTokenizer,
    DynamicCache,
    Qwen3VLConfig,
    Qwen3VLModel,
    Qwen3_5Config,
)
from transformers.cache_utils import LinearAttentionCacheLayerMixin
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

from video_search.v1.cutter import make_hires_motion_strip

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parents[3]
INT8_DIR = ROOT / "models" / "int8"

SYSTEM_PROMPT = (
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".'
)
SCREEN_JUMP_INSTR = (
    "Does this exact screenshot directly show the visual detail in the viewer query? "
    "Confirm the requested words, labels, digits, shapes, colors, or arrangement in the pixels. "
    "Reject near matches and blank frames. The timestamp should be used only if the requested detail "
    "is already visible in this screenshot."
)
SCREEN_DOC_TEXT = "Screenshot captured in the selected short clip."
SCREEN_THUMBNAIL_SIZE = (960, 540)

_KEV_SPECIAL = ["<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>"]
_KEV_SPECIAL_RE = re.compile(r"<\|([A-Za-z0-9_]+)\|>")
_ROW_PASS_TOKENS = 16384


def _materialize_meta_buffers(model: nn.Module, device: torch.device) -> None:
    """Materialize any leaf submodule buffers left on `meta` (e.g., RotaryEmbedding / ScaledWordEmbedding)."""
    for mod_name, sub in list(model.named_modules()):
        if not mod_name:
            continue
        meta_bufs = [
            b_name for b_name, b in sub.named_buffers(recurse=False) if b is not None and b.device.type == "meta"
        ]
        if not meta_bufs:
            continue
        if hasattr(sub, "scalar_embed_scale") and meta_bufs == ["embed_scale"]:
            sub._buffers["embed_scale"] = torch.tensor(sub.scalar_embed_scale, device=device)
            continue
        parent, attr = ti8.get_submodule_and_attr(model, mod_name)
        with torch.device("cpu"):
            new_sub = type(sub)(config=sub.config).to(device)
        setattr(parent, attr, new_sub)

    leftover = [
        n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.device.type == "meta"
    ]
    if leftover:
        raise RuntimeError(f"Unmaterialized meta tensors remaining ({len(leftover)}): {leftover[:6]}")


def _stream_safetensors_into_meta_model(
    model: nn.Module,
    ckpt_dir: Path,
    manifest: dict[str, Any],
    device: torch.device,
) -> None:
    for mod_prefix in manifest["quantized_modules"]:
        parent, attr = ti8.get_submodule_and_attr(model, mod_prefix)
        old_lin: nn.Linear = getattr(parent, attr)
        setattr(
            parent,
            attr,
            ti8.TritonINT8Linear(
                old_lin.in_features,
                old_lin.out_features,
                has_bias=(old_lin.bias is not None),
                device="meta",
            ),
        )

    dev_str = str(device)
    for sh_name in manifest["shards"]:
        with safe_open(str(ckpt_dir / sh_name), framework="pt", device=dev_str) as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                mod, attr = ti8.get_submodule_and_attr(model, key)
                if attr in mod._parameters:
                    mod._parameters[attr] = nn.Parameter(tensor, requires_grad=False)
                elif attr in mod._buffers:
                    mod._buffers[attr] = tensor
                else:
                    raise KeyError(f"Unexpected tensor key {key!r} on {type(mod).__name__}")

    _materialize_meta_buffers(model, device)
    model.eval()


class PointerHead(nn.Module):
    """Kev pointer readout head (`head.pt`)."""

    def __init__(self, d: int, dp: int = 256):
        super().__init__()
        self.q = nn.Linear(d, dp)
        self.k = nn.Linear(d, dp)
        self.scale = 1.0 / math.sqrt(dp)
        self.temperature = 1.0

    def forward(self, h_decide: torch.Tensor, h_opts: torch.Tensor) -> torch.Tensor:
        z = (self.k(h_opts) @ self.q(h_decide)) * self.scale
        return z if self.training or self.temperature == 1.0 else z / self.temperature


def _kev_user_tokens(tok: Any, text: str) -> list[int]:
    return tok(_KEV_SPECIAL_RE.sub(r"<\u00a6\1\u00a6>", text), add_special_tokens=False).input_ids


def _kev_encode_rows(
    tok: Any,
    rec: dict[str, Any],
    max_state: int = 4000,
    max_branch: int = 8192,
    strict: bool = True,
) -> tuple[list[int], list[int], list[dict[str, Any]]]:
    state_tokens = _kev_user_tokens(tok, rec["state"])
    if strict and len(state_tokens) + 1 > max_state:
        raise ValueError(f"Kev state exceeds {max_state} tokens ({len(state_tokens) + 1})")
    s_ids = [tok.convert_tokens_to_ids(_KEV_SPECIAL[0])] + state_tokens[: max_state - 1]
    s_pos = list(range(len(s_ids)))
    q_id, o_id, c_id, d_id = (tok.convert_tokens_to_ids(t) for t in _KEV_SPECIAL[1:])

    rows: list[dict[str, Any]] = []
    p0 = len(s_ids)
    for q in rec["questions"]:
        instr = [q_id] + _kev_user_tokens(tok, q["instr"])
        spans = [[o_id] + _kev_user_tokens(tok, o) + [c_id] for o in q["options"]]
        br = instr + [t for sp in spans for t in sp] + [d_id]
        if len(br) > max_branch - p0:
            raise ValueError(f"Kev branch too long: {len(br)} tokens with {p0}-token state")
        ends, cursor = [], len(instr)
        for sp in spans:
            cursor += len(sp)
            ends.append(cursor - 1)
        rows.append(
            {
                "ids": br,
                "pos": list(range(p0, p0 + len(br))),
                "decide": len(br) - 1,
                "opts": ends,
            }
        )
    return s_ids, s_pos, rows


class Gemma2Int8Embedder:
    """Zero-CPU-RAM loader + SentenceTransformer wrapper for `embeddinggemma-2-int8`."""

    def __init__(self, ckpt_dir: str | Path = INT8_DIR / "embeddinggemma-2-int8", device: str = "cuda:0"):
        self.ckpt_dir = Path(ckpt_dir)
        self.device = torch.device(device)
        manifest = json.loads((self.ckpt_dir / "int8_manifest.json").read_text("utf-8"))

        torch.cuda.synchronize(self.device)
        v0 = torch.cuda.memory_allocated(self.device)
        t0 = time.perf_counter()

        cfg = AutoConfig.from_pretrained(str(self.ckpt_dir), local_files_only=True)
        cfg.audio_config = None
        cfg._attn_implementation = "sdpa"
        with torch.device("meta"):
            auto_model = AutoModel.from_config(cfg)

        _stream_safetensors_into_meta_model(auto_model, self.ckpt_dir, manifest, self.device)

        orig_load_model = Transformer._load_model
        try:
            Transformer._load_model = lambda _self, *_a, **_kw: auto_model
            self.st = SentenceTransformer(
                str(self.ckpt_dir),
                device=str(self.device),
                config_kwargs={"audio_config": None},
                trust_remote_code=False,
                local_files_only=True,
            )
        finally:
            Transformer._load_model = orig_load_model
        self.st.eval()

        torch.cuda.synchronize(self.device)
        self.load_seconds = round(time.perf_counter() - t0, 3)
        self.vram_mib = round((torch.cuda.memory_allocated(self.device) - v0) / (1024**2), 1)

    def encode_queries(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        return np.asarray(
            self.st.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                prompt_name="SearchQuery",
            ),
            dtype=np.float32,
        )

    def encode_lines(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        return np.asarray(
            self.st.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                prompt_name="Document",
            ),
            dtype=np.float32,
        )

    def encode_frames(self, paths: list[str], batch_size: int = 16) -> np.ndarray:
        return np.asarray(
            self.st.encode(
                [{"image": p} for p in paths],
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

    def encode_big_docs(self, docs: list[Any], batch_size: int = 2) -> np.ndarray:
        return np.asarray(
            self.st.encode(
                docs,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                processing_kwargs={"image": {"max_soft_tokens": 140}, "text": {"truncation": True}},
            ),
            dtype=np.float32,
        )

    def encode_small_docs(self, docs: list[Any], batch_size: int = 16) -> np.ndarray:
        return np.asarray(
            self.st.encode(docs, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )

    def unload(self) -> None:
        del self.st
        gc.collect()
        torch.cuda.empty_cache()


class QwenVLRerankerInt8:
    """Zero-CPU-RAM loader + Fused Triton W8A8 scorer for `qwen3-vl-reranker-2b-int8`."""

    def __init__(self, ckpt_dir: str | Path = INT8_DIR / "qwen3-vl-reranker-2b-int8", device: str = "cuda:0"):
        self.ckpt_dir = Path(ckpt_dir)
        self.device = torch.device(device)
        manifest = json.loads((self.ckpt_dir / "int8_manifest.json").read_text("utf-8"))

        torch.cuda.synchronize(self.device)
        v0 = torch.cuda.memory_allocated(self.device)
        t0 = time.perf_counter()

        self.processor = AutoProcessor.from_pretrained(str(self.ckpt_dir), trust_remote_code=False, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"

        cfg = Qwen3VLConfig.from_pretrained(str(self.ckpt_dir), local_files_only=True)
        cfg._attn_implementation = "sdpa"
        cfg.text_config._attn_implementation = "sdpa"
        cfg.vision_config._attn_implementation = "sdpa"

        with torch.device("meta"):
            backbone = Qwen3VLModel(cfg)

        _stream_safetensors_into_meta_model(backbone, self.ckpt_dir, manifest, self.device)
        self.backbone = backbone
        self.yes_minus_no = torch.load(self.ckpt_dir / "yes_minus_no.pt", map_location=self.device).to(torch.bfloat16)
        self.system = SYSTEM_PROMPT
        self._img_cache: dict[tuple[str, tuple[int, int]], Image.Image] = {}

        torch.cuda.synchronize(self.device)
        self.load_seconds = round(time.perf_counter() - t0, 3)
        self.vram_mib = round((torch.cuda.memory_allocated(self.device) - v0) / (1024**2), 1)

    def _get_image(self, ref: Any, thumb_size: tuple[int, int] = (560, 320)) -> Image.Image:
        if isinstance(ref, Image.Image):
            return ref
        if isinstance(ref, tuple) and ref[0] == "hires_strip":
            return make_hires_motion_strip(ref[1])
        key = (str(ref), thumb_size)
        if key not in self._img_cache:
            if len(self._img_cache) > 256:
                self._img_cache.clear()
            with Image.open(ref) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail(thumb_size)
                self._img_cache[key] = rgb
        return self._img_cache[key]

    def _score_homogeneous(self, items: list[tuple[str, str, Any, str]], batch_size: int) -> list[float]:
        out: list[float] = []
        with torch.inference_mode():
            for a in range(0, len(items), batch_size):
                chunk = items[a : a + batch_size]
                chats = [
                    [
                        {"role": "system", "content": [{"type": "text", "text": self.system}]},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": f"<Instruct>: {ins}\n<Query>: {q}\n<Document>:"},
                                {"type": "image", "image": self._get_image(img_ref, (560, 320))},
                                {"type": "text", "text": d_txt},
                            ],
                        },
                    ]
                    for ins, q, img_ref, d_txt in chunk
                ]
                inp = self.processor.apply_chat_template(
                    chats,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    processor_kwargs={"padding": True, "truncation": False},
                ).to(self.device)
                logits = self.backbone(**inp, use_cache=False).last_hidden_state[:, -1] @ self.yes_minus_no
                out.extend(logits.float().cpu().tolist())
        return out

    def score_batch(self, items: list[tuple[str, str, Any, str]], batch_size: int = 12) -> list[float]:
        """Score `(instruct, query, image_or_strip, doc_text)` items, grouping strips separately to avoid padding waste."""
        if not items:
            return []
        frame_idxs = [i for i, it in enumerate(items) if not (isinstance(it[2], tuple) and it[2][0] == "hires_strip")]
        strip_idxs = [i for i, it in enumerate(items) if isinstance(it[2], tuple) and it[2][0] == "hires_strip"]
        if not frame_idxs or not strip_idxs:
            return self._score_homogeneous(items, batch_size)

        scores = [0.0] * len(items)
        for idx, val in zip(frame_idxs, self._score_homogeneous([items[i] for i in frame_idxs], batch_size), strict=True):
            scores[idx] = val
        strip_bs = max(1, batch_size // 2)
        for idx, val in zip(strip_idxs, self._score_homogeneous([items[i] for i in strip_idxs], strip_bs), strict=True):
            scores[idx] = val
        return scores

    def score_screen_frames(self, question: str, frames: list[dict], batch_size: int = 12) -> list[float]:
        if not frames:
            return []
        out: list[float] = []
        with torch.inference_mode():
            for a in range(0, len(frames), batch_size):
                chunk = frames[a : a + batch_size]
                chats = [
                    [
                        {"role": "system", "content": [{"type": "text", "text": self.system}]},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": f"<Instruct>: {SCREEN_JUMP_INSTR}\n<Query>: {question}\n<Document>:"},
                                {"type": "image", "image": self._get_image(f["path"], SCREEN_THUMBNAIL_SIZE)},
                                {"type": "text", "text": SCREEN_DOC_TEXT},
                            ],
                        },
                    ]
                    for f in chunk
                ]
                inp = self.processor.apply_chat_template(
                    chats,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    processor_kwargs={"padding": True, "truncation": False},
                ).to(self.device)
                logits = self.backbone(**inp, use_cache=False).last_hidden_state[:, -1] @ self.yes_minus_no
                out.extend(logits.float().cpu().tolist())
        return out

    def unload(self) -> None:
        self._img_cache.clear()
        del self.backbone
        del self.yes_minus_no
        gc.collect()
        torch.cuda.empty_cache()


class Kev4BInt8:
    """Zero-CPU-RAM loader + Fused Triton W8A8 + Fused Triton FLA Gated-DeltaNet engine for `kev-4b-int8`."""

    ROUTE_CLASSIFIER = (
        "Which evidence type would directly answer the viewer? If the request asks what is visibly shown, "
        "happening, worn, written, or displayed on screen, pick SCREEN. Pick SPEECH for what was spoken or explained."
    )
    ROUTE_SIGNALS = [
        "SPEECH: the words spoken by a person, captured in subtitles.",
        "SCREEN: the actual visual frames, actions, objects, people, and text on screen.",
    ]

    def __init__(self, ckpt_dir: str | Path = INT8_DIR / "kev-4b-int8", device: str = "cuda:0"):
        self.ckpt_dir = Path(ckpt_dir)
        self.device = torch.device(device)
        manifest = json.loads((self.ckpt_dir / "int8_manifest.json").read_text("utf-8"))

        torch.cuda.synchronize(self.device)
        v0 = torch.cuda.memory_allocated(self.device)
        t0 = time.perf_counter()

        self.tok = AutoTokenizer.from_pretrained(str(self.ckpt_dir), local_files_only=True)
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        full_cfg = Qwen3_5Config.from_pretrained(str(self.ckpt_dir), local_files_only=True)
        txt_cfg = full_cfg.get_text_config()
        txt_cfg._attn_implementation = "sdpa"

        with torch.device("meta"):
            lm = Qwen3_5TextModel(txt_cfg)

        _stream_safetensors_into_meta_model(lm, self.ckpt_dir, manifest, self.device)
        self.lm = lm

        head_meta = torch.load(self.ckpt_dir / "head.pt", map_location="cpu")
        head = PointerHead(txt_cfg.hidden_size, dp=int(manifest.get("head_dim", 256))).to(self.device)
        head.load_state_dict(head_meta["head"])
        head.temperature = float(manifest.get("temperature", head_meta.get("temperature", 1.0)))
        head.eval()
        self.head = head

        torch.cuda.synchronize(self.device)
        self.load_seconds = round(time.perf_counter() - t0, 3)
        self.vram_mib = round((torch.cuda.memory_allocated(self.device) - v0) / (1024**2), 1)

    def _pad_rows(self, rows: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_len = max(len(ids) for ids, _ in rows)
        ids = torch.full((len(rows), max_len), self.pad_id, device=self.device)
        pos = torch.zeros((len(rows), max_len), dtype=torch.long, device=self.device)
        att = torch.zeros((len(rows), max_len), dtype=torch.long, device=self.device)
        for i, (rid, rpos) in enumerate(rows):
            ids[i, : len(rid)] = torch.tensor(rid, device=self.device)
            pos[i, : len(rpos)] = torch.tensor(rpos, device=self.device)
            att[i, : len(rid)] = 1
        return ids, pos, att

    def probs(self, rec: dict[str, Any], max_state: int = 4000, max_branch: int = 8192, strict: bool = True) -> list[list[float]]:
        s_ids, s_pos, rows = _kev_encode_rows(self.tok, rec, max_state=max_state, max_branch=max_branch, strict=strict)
        prefix_len = len(s_ids)
        with torch.inference_mode():
            out_state = self.lm(
                input_ids=torch.tensor([s_ids], device=self.device),
                position_ids=torch.tensor([s_pos], device=self.device),
                past_key_values=DynamicCache(config=self.lm.config),
                use_cache=True,
            )
            cache = out_state.past_key_values
            chunk_sz = max(1, _ROW_PASS_TOKENS // (prefix_len + max(len(r["ids"]) for r in rows)))
            hs: list[torch.Tensor] = []
            for start in range(0, len(rows), chunk_sz):
                part = rows[start : start + chunk_sz]
                ids, pos, att = self._pad_rows([(r["ids"], r["pos"]) for r in part])
                replica = copy.copy(cache)
                replica.layers = [copy.copy(layer) for layer in cache.layers]
                for source, target in zip(cache.layers, replica.layers):
                    if isinstance(source, LinearAttentionCacheLayerMixin):
                        target.conv_states = source.conv_states.copy()
                        target.recurrent_states = source.recurrent_states.copy()
                        target.is_conv_states_initialized = source.is_conv_states_initialized.copy()
                        target.is_recurrent_states_initialized = source.is_recurrent_states_initialized.copy()
                        target.has_previous_state = source.has_previous_state.copy()
                        target.conv_kernel_size = source.conv_kernel_size.copy()
                replica.reorder_cache(torch.zeros(len(part), dtype=torch.long, device=self.device))
                att_full = torch.cat([torch.ones((len(part), prefix_len), dtype=torch.long, device=self.device), att], dim=1)
                h_batch = self.lm(
                    input_ids=ids, position_ids=pos, attention_mask=att_full, past_key_values=replica, use_cache=True
                ).last_hidden_state.float()
                hs.extend(h_batch[i, : len(r["ids"])] for i, r in enumerate(part))

            ps = [
                F.softmax(self.head(h[r["decide"]], h[torch.tensor(r["opts"], device=self.device)]), dim=-1)
                for h, r in zip(hs, rows, strict=True)
            ]
            return [p.tolist() for p in torch.cat(ps).cpu().split([len(p) for p in ps])]

    def route_query(self, title: str, lang: str, query: str) -> list[float]:
        state = f"Video: {title}\nLanguage: {lang}\nViewer query: {query}\n"
        rec = {"state": state, "questions": [{"instr": self.ROUTE_CLASSIFIER, "options": self.ROUTE_SIGNALS, "label": 0}]}
        p = self.probs(rec, max_state=2048, max_branch=4096, strict=True)[0]
        return [float(p[0]), float(p[1])]

    def unload(self) -> None:
        del self.lm
        del self.head
        del self.tok
        gc.collect()
        torch.cuda.empty_cache()


class UnifiedInt8Stack:
    """Resident 3-model Always-INT8 stack (`EmbeddingGemma-2` + `Qwen3-VL-Reranker-2B` + `Kev-4B`)."""

    def __init__(self, int8_dir: str | Path = INT8_DIR, device: str = "cuda:0"):
        self.int8_dir = Path(int8_dir)
        self.device = torch.device(device)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        self.gemma = Gemma2Int8Embedder(ckpt_dir=self.int8_dir / "embeddinggemma-2-int8", device=device)
        self.reranker = QwenVLRerankerInt8(ckpt_dir=self.int8_dir / "qwen3-vl-reranker-2b-int8", device=device)
        self.kev = Kev4BInt8(ckpt_dir=self.int8_dir / "kev-4b-int8", device=device)

        torch.cuda.synchronize(self.device)
        self.total_load_seconds = round(time.perf_counter() - t0, 3)
        self.total_vram_mib = round(torch.cuda.memory_allocated(self.device) / (1024**2), 1)
        self.peak_load_vram_mib = round(torch.cuda.max_memory_allocated(self.device) / (1024**2), 1)

    def stats(self) -> dict[str, Any]:
        return {
            "total_load_seconds": self.total_load_seconds,
            "total_resident_vram_mib": self.total_vram_mib,
            "peak_load_vram_mib": self.peak_load_vram_mib,
            "per_model": {
                "embeddinggemma_2_int8": {"load_s": self.gemma.load_seconds, "vram_mib": self.gemma.vram_mib},
                "qwen3_vl_reranker_2b_int8": {"load_s": self.reranker.load_seconds, "vram_mib": self.reranker.vram_mib},
                "kev_4b_int8": {"load_s": self.kev.load_seconds, "vram_mib": self.kev.vram_mib},
            },
        }

    def unload_all(self) -> None:
        self.gemma.unload()
        self.reranker.unload()
        self.kev.unload()
        gc.collect()
        torch.cuda.empty_cache()
