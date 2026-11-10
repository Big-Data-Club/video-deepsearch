"""Launch local Parakeet v2 without importing NeMo into Streamlit."""
from __future__ import annotations

from video_search.settings import PROJECT_ROOT

import json
import os
import subprocess
import wave
from pathlib import Path


def prepare_parakeet_batches(audio_path, folder):
    """Stream-decode bounded 30-second chunks, not the entire recording into RAM."""
    from imageio_ffmpeg import get_ffmpeg_exe
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    result = subprocess.run([get_ffmpeg_exe(), "-nostdin", "-y", "-i", str(audio_path),
                             "-map", "0:a:0", "-ar", "16000", "-ac", "1",
                             "-c:a", "pcm_s16le", "-f", "segment", "-segment_time", "30",
                             str(folder / "batch_%06d.wav")], capture_output=True,
                            encoding="utf-8", errors="replace",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise RuntimeError("Parakeet audio preparation failed: " + result.stderr[-800:])
    batches, cursor = [], 0.0
    for path in sorted(folder.glob("batch_*.wav")):
        with wave.open(str(path), "rb") as audio:
            duration = audio.getnframes() / audio.getframerate()
        batches.append({"path": str(path), "start": cursor, "end": cursor + duration})
        cursor += duration
    if not batches:
        raise ValueError("No audio found for Parakeet transcription.")
    return batches


def run_parakeet(batches, output, progress=print):
    project = PROJECT_ROOT
    python = project / ".venv-parakeet-win/Scripts/python.exe"
    if not python.is_file():
        raise RuntimeError("Parakeet is not installed. Run setup_parakeet.ps1 once, then retry.")
    manifest = Path(output).resolve().with_suffix(".parakeet-batches.json")
    manifest.write_text(json.dumps(batches, ensure_ascii=False), encoding="utf-8")
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        command = [str(python), str(project / "workers/parakeet_worker.py"), str(manifest),
                   str(Path(output).resolve()), "--ffmpeg", get_ffmpeg_exe()]
        tail = []
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace",
                              env={**os.environ, "PYTHONUTF8": "1"},
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
            for line in process.stdout:
                line = line.strip()
                tail = (tail + [line])[-20:]
                if line.startswith("Parakeet v2:"):
                    progress(line)
            if process.wait() != 0:
                raise RuntimeError("Parakeet worker failed:\n" + "\n".join(tail))
    finally:
        manifest.unlink(missing_ok=True)
    return json.loads(Path(output).read_text(encoding="utf-8"))
