"""Frame sampling, SigLIP 2, OCR and timestamp-aware rank fusion (no UI)."""
from __future__ import annotations

from video_search.settings import PROJECT_ROOT, load_settings, choice
from video_search.retrieval.vector_store import backend as vector_backend
_SETTINGS = load_settings()

import hashlib
import json
import math
import re
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

DEFAULT_MODEL_ID = "google/siglip2-base-patch16-224"
DEFAULT_REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
MANIFEST_VERSION = 4


@dataclass(frozen=True)
class VisualConfig:
    frame_backend: str = choice("frames", "backend", "ffmpeg_ssim", {"ffmpeg_ssim", "opencv_mse"})
    mse_threshold: float = _SETTINGS.get("frames", {}).get("mse_threshold", 500)
    ocr_backend: str = choice("ocr", "backend", "ppocr_gpu", {"ppocr_gpu", "paddleocr_vl"})
    interval_seconds: float = 2.0
    max_dimension: int = 960
    model_id: str = DEFAULT_MODEL_ID
    model_revision: str = DEFAULT_REVISION
    embedding_batch_size: int = 8
    ocr_enabled: bool = True
    ocr_min_confidence: float = _SETTINGS.get("ocr", {}).get("min_confidence", 0.5)
    ssim_threshold: float = _SETTINGS.get("frames", {}).get("ssim_threshold", 0.08)
    max_frame_gap: float = _SETTINGS.get("frames", {}).get("max_frame_gap", 15.0)

    def __post_init__(self):
        if not math.isfinite(self.interval_seconds) or self.interval_seconds <= 0:
            raise ValueError("The screenshot interval must be positive and finite.")
        if self.max_dimension < 32 or self.embedding_batch_size < 1:
            raise ValueError("Use a frame dimension of at least 32 and a positive batch size.")
        if not 0 <= self.ocr_min_confidence <= 1:
            raise ValueError("OCR confidence must be between zero and one.")
        if not 0 < self.ssim_threshold < 1 or self.max_frame_gap <= 0:
            raise ValueError("Invalid SSIM threshold or maximum frame gap.")


def source_fingerprint(path):
    """Hash the source, streamed to bound RAM use; timestamps alone are not identity."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def expected_manifest(source, config, text_model=None):
    return {
        "manifest_version": MANIFEST_VERSION,
        "source": {"name": Path(source).name, "sha256": source_fingerprint(source)},
        "sampler": {"interval_seconds": config.interval_seconds, "max_dimension": config.max_dimension,
                    "method": config.frame_backend, "mse_threshold": config.mse_threshold, "ssim_threshold": config.ssim_threshold,
                    "max_frame_gap": config.max_frame_gap, "comparison_width": 640},
        "model": {"id": config.model_id, "revision": config.model_revision, "input_size": 224},
        "vector_backend": vector_backend(),
        "ocr": {"enabled": config.ocr_enabled, "backend": config.ocr_backend,
                "min_confidence": config.ocr_min_confidence, "settings": _SETTINGS.get("ocr", {}),
                "model_files": {key: source_fingerprint(PROJECT_ROOT / value)
                    for key, value in _SETTINGS.get("ocr", {}).items()
                    if config.ocr_enabled and config.ocr_backend == "paddleocr_vl" and key in {"model_path", "mmproj_path"}}},
        "text_model": text_model,
    }


def manifest_compatible(manifest_path, expected):
    try:
        saved = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        return saved.get("complete") is True and all(saved.get(key) == value for key, value in expected.items())
    except (OSError, ValueError, AttributeError):
        return False


def extract_frames(video_path, thumbnail_dir, config):
    """Keep SSIM scene changes plus periodic frames, using actual source PTS.

    FFmpeg writes candidate JPEGs directly. showinfo reports the same frames'
    timestamps; an fps filter would invent timestamps instead of preserving PTS.
    """
    from imageio_ffmpeg import get_ffmpeg_exe
    from PIL import Image

    source, out = Path(video_path), Path(thumbnail_dir)
    if not source.is_file():
        raise FileNotFoundError(f"Video source does not exist: {source}")
    out.mkdir(parents=True, exist_ok=True)
    size = config.max_dimension
    filters = (f"setpts=PTS-STARTPTS,select='isnan(prev_selected_t)+gte(t-prev_selected_t,{config.interval_seconds})',"
               f"scale='min({size},iw)':'min({size},ih)':force_original_aspect_ratio=decrease,showinfo")
    command = [get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-i", str(source), "-map", "0:v:0",
               "-an", "-vf", filters, "-fps_mode", "vfr", "-q:v", "3", str(out / "frame_%06d.jpg")]
    timestamps, tail = [], []
    with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                          encoding="utf-8", errors="replace",
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
        for line in process.stderr:
            tail = (tail + [line.strip()])[-12:]
            match = re.search(r"\bn:\s*\d+.*?\bpts_time:([\d.eE+-]+)", line)
            if match:
                timestamps.append(float(match.group(1)))
        if process.wait() != 0:
            raise RuntimeError("Frame sampling failed: " + "\n".join(tail))
    paths = sorted(out.glob("frame_*.jpg"))
    if not paths or len(paths) != len(timestamps):
        raise ValueError("FFmpeg frame/timestamp counts disagree; rebuild the visual index.")
    records = []
    last_gray, last_time = None, None
    for path, timestamp in zip(paths, timestamps):
        with Image.open(path) as image:
            width, height = image.size
            preview = image.convert("L")
            preview.thumbnail((640, 640))
            gray = np.asarray(preview, dtype=np.float32)
        change = 1.0 if last_gray is None else 1.0 - frame_ssim(last_gray, gray)
        periodic = last_time is None or timestamp - last_time >= config.max_frame_gap
        if change < config.ssim_threshold and not periodic:
            path.unlink()
            continue
        last_gray, last_time = gray, timestamp
        records.append({"frame_id": path.stem, "timestamp": timestamp, "start": timestamp,
                        "end": timestamp, "thumbnail": path.name, "width": width, "height": height,
                        "selection": "change" if change >= config.ssim_threshold else "periodic",
                        "change_score": float(change),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return records


def frame_ssim(a, b):
    """Windowed grayscale SSIM, with the standard 11x11 Gaussian and constants."""
    import cv2
    if a.shape != b.shape:
        return 0.0
    a, b = a.astype(np.float32), b.astype(np.float32)
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = blur(a), blur(b)
    va, vb = blur(a*a) - ma*ma, blur(b*b) - mb*mb
    cov = blur(a*b) - ma*mb
    score = ((2*ma*mb + 6.5025)*(2*cov + 58.5225)) / ((ma*ma + mb*mb + 6.5025)*(va + vb + 58.5225))
    return float(np.clip(score[5:-5, 5:-5].mean(), -1, 1))


class SiglipEncoder:
    def __init__(self, model_id=DEFAULT_MODEL_ID, revision=DEFAULT_REVISION, device=None):
        import torch
        from transformers import AutoProcessor, SiglipModel

        self.torch = torch
        if device is None:
            # The app's two 4B text models already consume most of the GPU.
            device = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 3 * 1024**3 else "cpu"
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        cache = PROJECT_ROOT / "models" / "siglip2"
        from video_search.embeddings.assets import model_source
        source = model_source(model_id, revision)
        self.processor = AutoProcessor.from_pretrained(source, revision=revision, cache_dir=cache)
        self.model = SiglipModel.from_pretrained(source, revision=revision, cache_dir=cache,
                                                dtype=self.dtype).to(device).eval()
        self.model_id, self.revision = model_id, revision

    @property
    def dimension(self):
        return self.model.config.text_config.hidden_size

    def _features(self, outputs):
        # Transformers 5 returns a pooling output; Transformers 4 returned a tensor.
        tensor = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs
        tensor = tensor.float()
        tensor = tensor / tensor.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return tensor.cpu().numpy().astype("float32")

    def encode_images(self, images, batch_size=8):
        from PIL import Image
        vectors = []
        with self.torch.inference_mode():
            for start in range(0, len(images), batch_size):
                batch = []
                for path in images[start:start + batch_size]:
                    with Image.open(path) as image:
                        batch.append(image.convert("RGB"))
                inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
                inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
                vectors.append(self._features(self.model.get_image_features(**inputs)))
        return np.concatenate(vectors) if vectors else np.empty((0, self.dimension), dtype="float32")

    def encode_text(self, queries):
        with self.torch.inference_mode():
            inputs = self.processor(text=list(queries), padding="max_length", truncation=True,
                                    max_length=self.model.config.text_config.max_position_embeddings,
                                    return_tensors="pt").to(self.device)
            return self._features(self.model.get_text_features(**inputs))


@lru_cache(maxsize=1)
def get_visual_encoder(model_id=DEFAULT_MODEL_ID, revision=DEFAULT_REVISION):
    return SiglipEncoder(model_id, revision)


# Preserve the original call names while allowing either vector backend.
from video_search.retrieval.vector_store import build_index as build_faiss, save_index, load_index


@lru_cache(maxsize=1)
def get_ocr_engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as exc:
        raise RuntimeError("Install rapidocr-onnxruntime with uv, or deselect Read screen text (OCR).") from exc
    return RapidOCR()


def run_ocr(image_path, engine=None, min_confidence=0.5):
    result, _ = (engine if engine is not None else get_ocr_engine())(str(image_path))
    good = [(str(text).strip(), float(score), np.asarray(box).tolist())
            for box, text, score in (result or []) if str(text).strip() and float(score) >= min_confidence]
    if not good:
        return "", 0.0, []
    return "\n".join(row[0] for row in good), float(np.mean([row[1] for row in good])), [row[2] for row in good]


def _moment(evidence, start=None, end=None):
    """One vote per branch per moment; repeated screenshots add no votes."""
    ranks = {}
    for hit in evidence:
        branch = hit["modality"]
        ranks[branch] = min(ranks.get(branch, math.inf), hit["source_rank"])
    thumbnails = sorted((hit for hit in evidence if hit.get("thumbnail_path")),
                        key=lambda hit: (hit["modality"] != "visual", hit["source_rank"]))
    return {"video_id": evidence[0].get("video_id", ""),
            "start": min(hit["start"] for hit in evidence) if start is None else start,
            "end": max(hit["end"] for hit in evidence) if end is None else end,
            "evidence": evidence, "modalities": sorted(ranks), "branch_ranks": ranks,
            "rank_score": sum(1 / (60 + rank) for rank in ranks.values()),
            "thumbnail_path": thumbnails[0]["thumbnail_path"] if thumbnails else None,
            "text": "\n".join(dict.fromkeys(hit.get("text", "") for hit in evidence if hit.get("text")))}


def group_hits(hits, tolerance=2.5, max_span=15.0):
    """Group adjacent timestamps with a cap so chains do not swallow a whole video."""
    ordered = sorted(({**hit, "source_rank": hit.get("source_rank", rank)} for rank, hit in enumerate(hits, 1)),
                     key=lambda hit: (hit.get("video_id", ""), hit["start"]))
    groups = []
    for hit in ordered:
        if (groups and hit.get("video_id", "") == groups[-1][0].get("video_id", "")
                and hit["start"] <= max(item["end"] for item in groups[-1]) + tolerance
                and hit["start"] - groups[-1][0]["start"] <= max_span):
            groups[-1].append(hit)
        else:
            groups.append([hit])
    return [_moment(group) for group in groups]


def rank_fuse(text_hits, ocr_hits, visual_hits, top_k=5, bucket_seconds=5.0, tolerance=2.5):
    """Fuse speech, OCR and image ranks, preserving separate evidence ranges.

    Screen hits anchor moments. A long transcript chunk can support an overlapping
    screen moment without moving its playback timestamp to the chunk's beginning.
    """
    if bucket_seconds <= 0:
        raise ValueError("Time bucket size must be positive.")
    ranked = [[{**hit, "source_rank": rank} for rank, hit in enumerate(hits, 1)]
              for hits in (text_hits, ocr_hits, visual_hits)]
    buckets = {}
    for hit in ranked[1] + ranked[2]:
        key = (hit.get("video_id", ""), int(hit["start"] // bucket_seconds))
        buckets.setdefault(key, []).append(hit)
    # Merge near-boundary buckets using timestamps, without collapsing long runs.
    screen = []
    bucket_moments = sorted((_moment(rows) for rows in buckets.values()),
                            key=lambda item: (item["video_id"], item["start"]))
    for moment in bucket_moments:
        if (screen and screen[-1]["video_id"] == moment["video_id"]
                and moment["start"] <= screen[-1]["end"] + tolerance
                and moment["end"] - screen[-1]["start"] <= 3 * bucket_seconds):
            screen[-1] = _moment(screen[-1]["evidence"] + moment["evidence"])
        else:
            screen.append(moment)
    unanchored = []
    for hit in ranked[0]:
        overlapping = [moment for moment in screen if moment["video_id"] == hit.get("video_id", "")
                       and hit["start"] <= moment["end"] + tolerance
                       and hit["end"] >= moment["start"] - tolerance]
        if overlapping:
            for moment in overlapping:
                moment["evidence"].append(hit)
        else:
            unanchored.append(hit)
    moments = [_moment(moment["evidence"], moment["start"], moment["end"]) for moment in screen]
    moments.extend(group_hits(unanchored, tolerance=tolerance))
    return sorted(moments, key=lambda item: (-item["rank_score"], min(item["branch_ranks"].values()),
                                           item["video_id"], item["start"]))[:max(0, top_k)]


def search_visual(index_path, frames_path, query, encoder, top_k=20, video_id=""):
    if not query.strip() or top_k <= 0:
        return []
    index = load_index(index_path)
    frames = [json.loads(line) for line in Path(frames_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if index.ntotal != len(frames):
        raise ValueError("Frame metadata and index disagree; rebuild visual indexing.")
    if not frames:
        return []
    vectors = np.asarray(encoder.encode_text([query]), dtype="float32")
    if vectors.shape != (1, index.d):
        raise ValueError("Query and cached frame model dimensions disagree; rebuild visual indexing.")
    scores, positions = index.search(vectors, min(top_k, index.ntotal))
    results = []
    for rank, (score, position) in enumerate(zip(scores[0], positions[0]), 1):
        frame = frames[position]
        path = Path(frames_path).parent / frame["thumbnail_path"]
        results.append({"evidence_id": frame["frame_id"], "video_id": video_id, "start": frame["start"],
                        "end": frame["end"], "modality": "visual", "thumbnail_path": str(path) if path.is_file() else None,
                        "branch_score": float(score), "source_rank": rank})
    return results
