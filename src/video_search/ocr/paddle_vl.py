"""GGUF worker isolated from Streamlit/Paddle's dependency environment."""
import json
import os
from pathlib import Path
import subprocess
import sys
from video_search.settings import PROJECT_ROOT

def run_vlm(root, settings, progress=print):
    python = Path(os.environ.get("VIDEO_SEARCH_VLM_PYTHON", sys.executable))
    options = {**settings}
    for key in ("model_path", "mmproj_path"):
        path = Path(options[key])
        options[key] = str(path if path.is_absolute() else PROJECT_ROOT / path)
        if not Path(options[key]).is_file():
            raise FileNotFoundError(f"Missing GGUF asset: {options[key]}")
    config = Path(root) / "vlm-settings.json"
    config.write_text(json.dumps(options), encoding="utf-8")
    progress("Running PaddleOCR-VL GGUF worker...")
    subprocess.run([str(python), str(PROJECT_ROOT / "workers/paddle_vl_worker.py"),
                    str(Path(root).resolve()), str(config.resolve())], check=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
