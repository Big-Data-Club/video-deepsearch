"""Prefetch model assets with pinned revisions and resumable HF downloads.

By default downloads the Video Deepsearch v1.0 checkpoints (prior to `scripts/convert_models_int8.py`).
Pass `--legacy` to download the v0.x-beta Streamlit/CLI OCR+Parakeet checkpoints, or `--all` for both.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "models/.hf"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
from huggingface_hub import HfApi, snapshot_download

V1_MODELS = [
    ("google/embeddinggemma-2", "v1-fp16/embeddinggemma-2", "f9972ac22e696a105c482202646979e33e4b5a1e", "sentence_transformers"),
    ("Qwen/Qwen3-VL-Reranker-2B", "v1-fp16/qwen3-vl-reranker-2b", "4bd860ac4f15ad1897a214615cccc700f8f71818", "transformers"),
    ("jaredpalmer/kev-4b", "v1-fp16/kev-4b", "6cfce5c2fa4b4bd64026336ab649c5ca78857d52", "kev"),
    ("Qwen/Qwen3.5-4B-Base", "v1-fp16/qwen3.5-4b-base", "1001bb4d826a52d1f399e183466143f4da7b741b", "transformers"),
]

LEGACY_MODELS = [
    ("Qwen/Qwen3-Embedding-0.6B", "text/qwen3", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", "transformers"),
    ("sentence-transformers/all-MiniLM-L6-v2", "text/minilm", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "transformers"),
    ("cross-encoder/ms-marco-MiniLM-L6-v2", "reranker-minilm", "233902d25c440f23af6f7d6e94d2946bac0bee0a", "transformers"),
    ("dolfsai/Qwen3-Reranker-0.6B-seq-cls-vllm-W8A8", "reranker-benchmark/small", "d529c1b819d8de99ee2a98d9a5373a338a3c8f74", "transformers"),
    ("google/siglip2-base-patch16-224", "siglip2", "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2", "transformers"),
    ("nvidia/parakeet-tdt-0.6b-v2", "parakeet", "ae9ad07059c7c739ffaf932226a8fe64ae2620b0", "nemo"),
    ("PaddlePaddle/PP-OCRv6_small_det", "ppocr/det", "106c97591b235f607453300d9fc8c1cad1b25488", "paddle"),
    ("PaddlePaddle/PP-OCRv6_small_rec", "ppocr/rec", "bd619643acac4b9650c040234da8d944476ee3f1", "paddle"),
    ("SanjeevSOLANKI/PaddleOCR-VL-1.6-GGUF", "paddle-vl", "5621cad76de79b793ae45dbcb48153f12c72a7ac", "gguf"),
]

STATE = ROOT / "models/download_status.json"
lock = threading.Lock()
status = {}


def update(key, **fields):
    with lock:
        status.setdefault(key, {}).update(fields)
        temporary = STATE.with_suffix(".tmp")
        temporary.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(STATE)
    print(key + ": " + fields.get("status", "updated"), flush=True)


def download(task):
    repo, subdir, revision, kind = task
    destination = ROOT / "models" / subdir
    update(repo, status="resolving", destination=str(destination))
    try:
        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
        files = [s.rfilename for s in info.siblings]
        if kind == "gguf":
            chosen = ["PaddleOCR-VL-1.6-Q4_K_M.gguf", "PaddleOCR-VL-1.6-mmproj.gguf"]
        elif kind == "nemo":
            chosen = [f for f in files if f.endswith((".nemo", ".yaml", ".json", ".md")) and "/" not in f]
        elif kind == "paddle":
            chosen = [f for f in files if not f.startswith(".")]
        elif kind == "kev":
            chosen = [f for f in files if f.endswith((".json", ".safetensors", ".pt", ".md"))]
        elif kind == "sentence_transformers":
            chosen = [
                f for f in files
                if not f.startswith(("onnx/", "openvino/", "tflite/"))
                and f.endswith((".json", ".safetensors", ".txt", ".model", ".py", ".md"))
            ]
        else:
            chosen = [
                f for f in files
                if not f.startswith(("onnx/", "openvino/", "tflite/"))
                and f.endswith((".json", ".safetensors", ".txt", ".model", ".py", ".md"))
            ]
            if not any(f.endswith(".safetensors") for f in chosen):
                chosen += [f for f in files if f == "pytorch_model.bin"]
        missing = set(chosen) - set(files)
        if missing:
            raise ValueError(f"Missing expected files: {sorted(missing)}")
        if not chosen:
            raise ValueError("No downloadable assets selected")
        total = sum(s.size or 0 for s in info.siblings if s.rfilename in chosen)
        update(repo, status="downloading", revision=info.sha, bytes=total, files=chosen)
        last_error = None
        for _ in range(3):
            try:
                snapshot_download(repo, revision=info.sha, local_dir=destination, allow_patterns=chosen, max_workers=2)
                last_error = None
                break
            except Exception as error:
                last_error = error
                print(f"Retry {repo}: {type(error).__name__}: {error}", flush=True)
                time.sleep(2)
        if last_error:
            raise last_error
        for sibling in info.siblings:
            if sibling.rfilename in chosen:
                path = destination / sibling.rfilename
                if not path.is_file() or (sibling.size and path.stat().st_size != sibling.size):
                    raise ValueError(f"Incomplete file: {sibling.rfilename}")
        record = {
            "repo": repo,
            "revision": info.sha,
            "files": chosen,
            "bytes": total,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        (destination / "download.complete.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        update(repo, status="complete")
        return True
    except Exception as error:
        update(repo, status="failed", error=f"{type(error).__name__}: {error}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Download Video Deepsearch model checkpoints.")
    parser.add_argument("--legacy", action="store_true", help="Download v0.x-beta Streamlit/CLI OCR+Parakeet models.")
    parser.add_argument("--all", action="store_true", help="Download both v1.0 and v0.x-beta models.")
    args = parser.parse_args()

    selected = V1_MODELS + LEGACY_MODELS if args.all else (LEGACY_MODELS if args.legacy else V1_MODELS)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        outcomes = list(executor.map(download, selected))
    print(f"Completed {sum(outcomes)}/{len(outcomes)} model downloads", flush=True)
    raise SystemExit(0 if all(outcomes) else 1)


if __name__ == "__main__":
    main()
