"""Use only completely downloaded local checkpoints; otherwise retain HF fallback."""
import json
from pathlib import Path
from video_search.settings import PROJECT_ROOT

LOCATIONS = {
    "Qwen/Qwen3-Embedding-0.6B": "text/qwen3",
    "sentence-transformers/all-MiniLM-L6-v2": "text/minilm",
    "all-MiniLM-L6-v2": "text/minilm",
    "cross-encoder/ms-marco-MiniLM-L6-v2": "reranker-minilm",
    "google/siglip2-base-patch16-224": "siglip2",
}

def model_source(model_id, revision=None):
    relative = LOCATIONS.get(model_id)
    if relative:
        folder = PROJECT_ROOT / "models" / relative
        marker = folder / "download.complete.json"
        if marker.is_file():
            record = json.loads(marker.read_text(encoding="utf-8"))
            if revision is None or record.get("revision") == revision:
                return str(folder)
    return model_id
