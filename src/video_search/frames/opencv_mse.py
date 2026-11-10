"""Adapt the original OpenCV/MSE sampler to production frame records."""
from pathlib import Path
import hashlib

def extract_frames(video_path, thumbnail_dir, config):
    from video_search.ocr.frames import extract_frames as original
    folder = Path(thumbnail_dir)
    records = original(str(video_path), str(folder), sample_rate=config.interval_seconds,
                       mse_threshold=config.mse_threshold, return_records=True)
    frames = []
    for row in records:
        old = Path(row["frame_path"])
        target = folder / old.name
        old.replace(target)
        timestamp = row["timestamp"]
        frames.append({"frame_id": target.stem, "timestamp": timestamp,
            "start": timestamp, "end": timestamp, "thumbnail": target.name,
            "selection": "mse", "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
    return frames
