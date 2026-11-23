"""Transactional local visual artifacts and shared app retrieval orchestration."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from video_search.settings import load_settings
from video_search.retrieval.vector_store import backend as vector_backend
from video_search.frames import extract_frames
from video_search.ocr.filters import filter_records, expand_occurrences

from video_search.embeddings.visual_search import (MANIFEST_VERSION, VisualConfig, build_faiss, expected_manifest,
                           get_visual_encoder, load_index, manifest_compatible,
                           rank_fuse, save_index, search_visual, source_fingerprint)


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def text_model_signature(retrieval):
    model = retrieval.model
    auto = model[0].auto_model
    return {"id": auto.name_or_path, "revision": getattr(auto.config, "_commit_hash", None),
            "dimension": model.get_embedding_dimension(), "max_length": model.max_seq_length,
            # FAISS stores normalized float32 vectors even when inference runs FP16.
            "dtype": "torch.float32", "vector_backend": vector_backend()}


def _assets(root, manifest):
    return {"root": root, "manifest": root / "manifest.json", "frames": root / "frames.jsonl",
            "ocr": root / "ocr.jsonl", "index": root / "visual.faiss", "ocr_index": root / "ocr.faiss",
            "frame_count": manifest["frame_count"], "ocr_count": manifest["ocr_count"],
            "embedding_dim": manifest["embedding_dim"], "metadata": manifest}


def visual_assets_for_job(job_folder, source_video=None):
    root = Path(job_folder) / "visual"
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if (not manifest.get("complete") or manifest.get("manifest_version") != MANIFEST_VERSION
                or manifest.get("vector_backend") != vector_backend()):
            return None
        frames, ocr = load_jsonl(root / "frames.jsonl"), load_jsonl(root / "ocr.jsonl")
        index = load_index(root / "visual.faiss")
        if (index.d != manifest["embedding_dim"] or index.ntotal != len(frames)
                or len(frames) != manifest["frame_count"] or len(ocr) != manifest["ocr_count"]):
            return None
        if not frames or any(not (root / frame["thumbnail_path"]).is_file() for frame in frames):
            return None
        if ocr and manifest.get("text_model"):
            ocr_index = load_index(root / "ocr.faiss")
            if ocr_index.ntotal != len(ocr) or ocr_index.d != manifest["text_model"]["dimension"]:
                return None
        if source_video is not None and source_fingerprint(source_video) != manifest["source"]["sha256"]:
            return None
        return _assets(root, manifest)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError):
        return None


def _remove_build_directory(path, parent):
    # Only private build/backup folders inside this job may be removed recursively.
    path, parent = Path(path).resolve(), Path(parent).resolve()
    if path.parent != parent or not path.name.startswith(".visual-"):
        raise ValueError("Unexpected visual temporary-directory path.")
    if path.exists():
        shutil.rmtree(path)


def build_visual_assets(video_id, job_folder, source_video, config=None, progress=print,
                        encoder=None, ocr_engine=None, text_retrieval=None):
    config = config or VisualConfig()
    folder = Path(job_folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    target, backup = folder / "visual", folder / ".visual-previous"
    signature = text_model_signature(text_retrieval) if config.ocr_enabled and text_retrieval else None
    expected = expected_manifest(source_video, config, signature)
    lock = folder / ".visual-build.lock"
    try:
        handle = lock.open("x")
    except FileExistsError as exc:
        raise RuntimeError(f"A visual build is already in progress. If the server stopped mid-build, remove {lock} and retry.") from exc
    temporary = None
    try:
        handle.close()
        if backup.exists() and not target.exists():
            backup.replace(target)
        if manifest_compatible(target / "manifest.json", expected):
            cached = visual_assets_for_job(folder)
            if cached:
                progress(f"Reusing visual index ({cached['frame_count']} frames).")
                return cached
        if backup.exists():
            _remove_build_directory(backup, folder)
        temporary = Path(tempfile.mkdtemp(prefix=".visual-build-", dir=folder))
        evidence = folder / "visual-evidence"
        evidence_key = {key: expected[key] for key in ("source", "sampler", "ocr")}
        reused = False
        for candidate in (target, evidence):
            try:
                metadata = json.loads((candidate / "manifest.json").read_text(encoding="utf-8"))
                if any(metadata.get(key) != value for key, value in evidence_key.items()):
                    continue
                frames = load_jsonl(candidate / "frames.jsonl")
                records = load_jsonl(candidate / "ocr.jsonl")
                if not frames or any(not (candidate / row["thumbnail_path"]).is_file() for row in frames):
                    continue
                shutil.copytree(candidate / "thumbnails", temporary / "thumbnails")
                for name in ("frames.jsonl", "ocr.jsonl", "ocr.raw.jsonl", "ocr-runtime.json"):
                    if (candidate / name).exists():
                        shutil.copy2(candidate / name, temporary / name)
                reused = True
                progress("Reusing saved screenshots and OCR; rebuilding only search vectors.")
                break
            except (OSError, ValueError, KeyError, TypeError):
                continue
        if not reused:
            progress("Sampling timestamped screenshots...")
            frames = extract_frames(source_video, temporary / "thumbnails", config)
            for frame in frames:
                frame["thumbnail_path"] = "thumbnails/" + frame.pop("thumbnail")
            _jsonl(temporary / "frames.jsonl", frames)

        records = records if reused else []
        if config.ocr_enabled and not reused:
            from video_search.ocr.paddle_gpu import run_gpu_ocr
            progress("Running PP-OCRv6 small on GPU...")
            if config.ocr_backend == "ppocr_gpu":
                run_gpu_ocr(temporary, config.ocr_min_confidence, progress)
            else:
                from video_search.ocr.paddle_vl import run_vlm
                run_vlm(temporary, load_settings()["ocr"], progress)
            records = load_jsonl(temporary / "ocr.jsonl")
            _jsonl(temporary / "ocr.raw.jsonl", records)
            records = filter_records(records, {**load_settings().get("ocr", {}), "min_confidence": config.ocr_min_confidence})
            _jsonl(temporary / "ocr.jsonl", records)
        elif not reused:
            _jsonl(temporary / "ocr.jsonl", records)

        encoder = encoder or get_visual_encoder(config.model_id, config.model_revision)
        progress(f"Embedding {len(frames)} screenshots on {getattr(encoder, 'device', 'CPU')}...")
        vectors = encoder.encode_images([temporary / frame["thumbnail_path"] for frame in frames],
                                        batch_size=config.embedding_batch_size)
        if len(vectors) != len(frames):
            raise ValueError("The encoder returned an unexpected number of frame vectors.")
        save_index(build_faiss(vectors), temporary / "visual.faiss")


        if records and text_retrieval:
            progress("Embedding screen text for semantic OCR search...")
            save_index(text_retrieval.build_index(records), temporary / "ocr.faiss")
        manifest = {**expected, "video_id": video_id, "complete": True, "frame_count": len(frames),
                    "ocr_count": len(records), "embedding_dim": int(vectors.shape[1]),
                    "encoder_dtype": str(getattr(encoder, "dtype", "float32")),
                    "encoder_device": getattr(encoder, "device", "cpu")}
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        # Preserve the old complete index if publication fails. A crash leaves the backup recoverable.
        if target.exists():
            target.replace(backup)
        try:
            temporary.replace(target)
        except BaseException:
            if backup.exists() and not target.exists():
                backup.replace(target)
            raise
        _remove_build_directory(backup, folder)
        progress(f"Visual index ready: {len(frames)} screenshots, {len(records)} screen-text records.")
        return _assets(target, manifest)
    finally:
        if temporary is not None and temporary.exists():
            _remove_build_directory(temporary, folder)
        lock.unlink(missing_ok=True)


def combined_search(query, video, mode, top_k, get_retrieval, hybrid_search, bm25_search, text_rrf,
                    *, trace=False):
    """Independent search branches: a model failure never discards other evidence."""
    if mode not in {"combined", "text", "speech", "visual", "ocr"}:
        raise ValueError("Unknown search mode.")
    if not query.strip():
        return [], {}
    started = time.perf_counter()
    text_hits, ocr_hits, visual_hits, warnings = [], [], [], []
    assets = video.get("visual_assets")
    if mode in {"combined", "text", "speech"}:
        try:
            speech, _ = hybrid_search(query, video, top_k=20)
        except Exception as error:
            warnings.append(f"Speech semantic search failed; using keyword matches: {type(error).__name__}: {error}")
            speech = bm25_search(query, video["chunks"], top_k=20)
        text_hits = [{**row, "video_id": video["id"], "modality": "transcript",
                      "evidence_id": f"speech_{row['chunk_id']}"} for row in speech]
    if mode in {"combined", "text", "ocr"} and assets:
        try:
            rows = load_jsonl(assets["ocr"])
            lexical = bm25_search(query, rows, top_k=20)
            ranked = lexical
            if rows:
                try:
                    retrieval = get_retrieval()
                    signature = assets["metadata"].get("text_model")
                    if signature != text_model_signature(retrieval):
                        raise ValueError("OCR model/index mismatch. Resume / rebuild this job.")
                    dense = retrieval.search(query, load_index(assets["ocr_index"]), rows, top_k=20)
                    candidates = [{**row, "context": row["text"]} for row in text_rrf(dense, lexical)]
                    ranked = retrieval.rerank(query, candidates, top_k=20) if candidates else []
                except Exception as error:
                    warnings.append(f"OCR semantic search failed; using keyword matches: {type(error).__name__}: {error}")
            ocr_hits = [{**row, "evidence_id": f"ocr_{row['frame_id']}", "video_id": video["id"],
                         "modality": "ocr", "thumbnail_path": str(assets["root"] / row["thumbnail_path"])}
                        for row in expand_occurrences(ranked)]
        except Exception as error:
            warnings.append(f"Screen-text search failed: {type(error).__name__}: {error}")
    if mode in {"combined", "visual"} and assets:
        try:
            model = assets["metadata"]["model"]
            encoder = get_visual_encoder(model["id"], model["revision"])
            visual_hits = search_visual(assets["index"], assets["frames"], query, encoder, 20, video["id"])
        except Exception as error:
            warnings.append(f"Image search failed: {type(error).__name__}: {error}")
    if not assets and mode in {"combined", "visual", "ocr"}:
        warnings.append("No completed visual/OCR index. Use Resume / rebuild selected job with visual indexing enabled.")
    moments = rank_fuse(text_hits, ocr_hits, visual_hits, top_k=top_k)
    timings = {"total": time.perf_counter() - started, "speech": len(text_hits),
               "ocr": len(ocr_hits), "visual": len(visual_hits), "warnings": warnings}
    if trace:
        timings["candidates"] = {"speech": text_hits, "ocr": ocr_hits, "visual": visual_hits}
    return moments, timings
