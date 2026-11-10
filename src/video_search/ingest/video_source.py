"""One cached YouTube video, with sound, for processing and local playback."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path


def probe_video(path):
    """Validate streams without decoding or loading the video into memory."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("Install FFmpeg/ffprobe on PATH to validate downloaded videos.")
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries",
         "stream=codec_type,codec_name,height:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise ValueError("Video validation failed: " + result.stderr[-500:])
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), {})
    duration = float(data.get("format", {}).get("duration", 0))
    if (video.get("codec_name") != "h264" or audio.get("codec_name") != "aac"
            or not 0 < video.get("height", 0) <= 720 or duration <= 0):
        raise ValueError("Expected a playable MP4 with H.264 video (up to 720p), AAC audio and a positive duration.")
    return {"duration": duration, "height": video["height"], "video_codec": "h264", "audio_codec": "aac"}


def download_youtube_video(video_id, folder, progress=print, on_progress=None):
    """Resume partial transfers; publish only a verified audio+video MP4."""
    from imageio_ffmpeg import get_ffmpeg_exe
    from yt_dlp import YoutubeDL

    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Invalid YouTube video ID.")
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "source.mp4"
    if target.is_file():
        try:
            probe_video(target)
        except (ValueError, subprocess.TimeoutExpired):
            progress("Saved video is incomplete or incompatible; downloading a replacement.")
        else:
            progress("Reusing the saved video with audio for processing and playback.")
            if on_progress:
                on_progress(1.0, "Saved video ready")
            return target

    staging = folder / ".video-download"
    if staging.resolve().parent != folder:
        raise ValueError("Unexpected video download directory.")
    staging.mkdir(exist_ok=True)
    last_update = 0.0

    def hook(status):
        nonlocal last_update
        if not on_progress or status.get("status") != "downloading":
            return
        now = time.monotonic()
        if now - last_update < .25:
            return
        last_update = now
        total = status.get("total_bytes") or status.get("total_bytes_estimate")
        if total:
            ratio = min(1.0, status.get("downloaded_bytes", 0) / total)
            on_progress(ratio, "Downloading video/audio stream...")

    ffmpeg = shutil.which("ffmpeg")
    options = {
        "format": "bestvideo[height<=720][ext=mp4][vcodec^=avc1]+bestaudio[ext=m4a]/best[height<=720][ext=mp4][vcodec^=avc1][acodec^=mp4a]",
        "outtmpl": str(staging / "source.%(ext)s"), "merge_output_format": "mp4",
        "postprocessor_args": {"merger+ffmpeg_o": ["-movflags", "+faststart"]},
        "ffmpeg_location": str(Path(ffmpeg).parent) if ffmpeg else get_ffmpeg_exe(),
        "noplaylist": True, "continuedl": True, "noprogress": True, "concurrent_fragment_downloads": 4,
        "js_runtimes": {"node": {}}, "remote_components": ["ejs:github"],
        "progress_hooks": [hook],
    }
    cookie = Path(os.getenv("YOUTUBE_COOKIES_PATH", "cookies.txt"))
    if cookie.is_file():
        options["cookiefile"] = str(cookie.resolve())
    progress("Downloading one video with sound (up to 720p) for processing and search playback...")
    with YoutubeDL(options) as downloader:
        info = downloader.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
    completed = staging / "source.mp4"
    metadata = probe_video(completed)
    completed.replace(target)
    job = folder / "job.json"
    try:
        saved = json.loads(job.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    saved.update(title=info.get("title", video_id), youtube_id=video_id,
                 media={"path": "source.mp4", **metadata})
    temporary = job.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(job)
    # Retain partials on failure, but remove only this job's private staging on success.
    if staging.resolve().parent != folder or staging.name != ".video-download":
        raise ValueError("Unexpected video download cleanup directory.")
    shutil.rmtree(staging)
    progress("Video saved with audio; transcription, screenshots and playback reuse this file.")
    if on_progress:
        on_progress(1.0, "Video with audio ready")
    return target
