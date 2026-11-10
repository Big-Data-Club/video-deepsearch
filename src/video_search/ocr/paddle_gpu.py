"""Launch the pinned Paddle GPU runtime separately to avoid CUDA package conflicts."""
from video_search.settings import PROJECT_ROOT

import subprocess
import os
from pathlib import Path


def wsl_path(path):
    path = Path(path).resolve()
    return "/mnt/" + path.drive[0].lower() + path.as_posix()[2:]


def run_gpu_ocr(root, confidence=.5, progress=print):
    project = PROJECT_ROOT
    native_python = project / ".venv-ocr-win/Scripts/python.exe"
    if native_python.is_file():
        command = [str(native_python), str(project / "workers/paddle_ocr_worker.py"), str(Path(root).resolve()),
                   "--confidence", str(confidence)]
    else:
        command = ["wsl", "-d", "Ubuntu", "--", wsl_path(project / ".venv-ocr/bin/python"),
                   wsl_path(project / "workers/paddle_ocr_worker.py"), wsl_path(root), "--confidence", str(confidence)]
    tail = []
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace",
                          env={**os.environ, "PYTHONUTF8": "1"},
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
        for line in process.stdout:
            tail = (tail + [line.strip()])[-15:]
            if line.startswith("GPU OCR:"):
                progress(line.strip())
        if process.wait() != 0:
            raise RuntimeError("PP-OCRv6 GPU worker failed: " + "\n".join(tail))
