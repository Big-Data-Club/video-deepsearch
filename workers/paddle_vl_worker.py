"""Adapter around the unmodified legacy VLMEngine."""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video_search.ocr.local_vlm import VLMEngine

def main():
    root, config = map(Path, sys.argv[1:3])
    options = json.loads(config.read_text(encoding="utf-8"))
    model = VLMEngine(**{key: options[key] for key in
        ("model_path", "mmproj_path", "n_gpu_layers", "n_ctx")})
    frames = [json.loads(line) for line in (root / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = []
    for frame in frames:
        text = model.extract_text(root / frame["thumbnail_path"], options.get("prompt", "OCR:"))
        if text.strip():
            rows.append({**{key: frame[key] for key in ("frame_id", "start", "end", "thumbnail_path")},
                         "chunk_id": len(rows), "text": text, "confidence": None, "boxes": []})
    (root / "ocr.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

if __name__ == "__main__":
    main()
