"""One-process local Parakeet v2 transcription worker.

The worker owns the NeMo import/model so the Streamlit process does not inherit
NeMo's large dependency tree. It accepts a JSON manifest of audio batches and
returns normalized timestamped segments.
"""
from __future__ import annotations

import argparse
import json
import os
import hashlib
import subprocess
import tempfile
from pathlib import Path


def _number(value):
    if hasattr(value, "total_seconds"):
        return float(value.total_seconds())
    return float(value)


def _wav_copy(source, ffmpeg):
    fd, name = tempfile.mkstemp(prefix="parakeet-", suffix=".wav")
    os.close(fd)
    target = Path(name)
    command = [ffmpeg, "-nostdin", "-y", "-i", str(source), "-ar", "16000", "-ac", "1",
               "-c:a", "pcm_s16le", str(target)]
    result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        target.unlink(missing_ok=True)
        raise RuntimeError(f"Audio conversion failed: {result.stderr[-800:]}")
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", required=True)
    args = parser.parse_args()

    import torch
    import nemo.collections.asr as nemo_asr

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Parakeet v2: loading on {device}", flush=True)
    local_dir = Path(__file__).resolve().parents[1] / "models/parakeet"
    local_model = local_dir / "parakeet-tdt-0.6b-v2.nemo"
    if local_model.is_file() and (local_dir / "download.complete.json").is_file():
        model = nemo_asr.models.ASRModel.restore_from(str(local_model), map_location=device)
    else:
        model = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt-0.6b-v2")
    model = model.to(device).eval()
    batches = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = []
    for number, batch in enumerate(batches, 1):
        source = Path(batch["path"])
        fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()
        cache_path = source.with_suffix(".parakeet.json")
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cached = None
        if (cached and cached.get("sha256") == fingerprint
                and cached.get("start") == batch["start"] and cached.get("end") == batch["end"]):
            rows.extend(cached["segments"])
            print(f"Parakeet v2: {number}/{len(batches)} audio batches (cached)", flush=True)
            continue
        wav = _wav_copy(batch["path"], args.ffmpeg)
        try:
            with torch.inference_mode():
                output = model.transcribe([str(wav)], timestamps=True, batch_size=1, num_workers=0)
            hypothesis = output[0]
            timestamp = getattr(hypothesis, "timestamp", {}) or {}
            segments = timestamp.get("segment", []) if isinstance(timestamp, dict) else []
            batch_rows = []
            for item in segments:
                text = str(item.get("segment", item.get("text", ""))).strip()
                start = max(batch["start"], batch["start"] + _number(item["start"]))
                end = min(batch["end"], batch["start"] + _number(item["end"]))
                if text and end > start:
                    batch_rows.append({"start": start, "end": end, "text": text})
            if not batch_rows and getattr(hypothesis, "text", "").strip():
                raise RuntimeError("Parakeet returned text without segment timestamps.")
            rows.extend(batch_rows)
            cache_tmp = cache_path.with_suffix(".tmp")
            cache_tmp.write_text(json.dumps({"sha256": fingerprint, "start": batch["start"],
                                             "end": batch["end"], "segments": batch_rows},
                                             ensure_ascii=False), encoding="utf-8")
            cache_tmp.replace(cache_path)
            print(f"Parakeet v2: {number}/{len(batches)} audio batches", flush=True)
        finally:
            wav.unlink(missing_ok=True)
    args.output.with_suffix(args.output.suffix + ".tmp").write_text(
        json.dumps({"model": "nvidia/parakeet-tdt-0.6b-v2", "device": device,
                    "segments": rows}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    args.output.with_suffix(args.output.suffix + ".tmp").replace(args.output)
    print(f"Parakeet v2: wrote {len(rows)} segments", flush=True)


if __name__ == "__main__":
    main()
