"""Fuse timestamped ASR transcript with timestamped scene OCR content."""

import argparse
import json
import re
from pathlib import Path


TIMESTAMP_RE = re.compile(
    r"\*\*\[(\d{2}):(\d{2}(?:\.\d+)?)\s*→\s*"
    r"(\d{2}):(\d{2}(?:\.\d+)?)\]\*\*\s*(.*)"
)
OCR_TIMESTAMP_RE = re.compile(r"\*\*\[(\d{2}):(\d{2}):(\d{2})\]\*\*")
PROJECT_ROOT = Path(__file__).resolve().parents[3] / "data" / "videos" / "legacy_bdc"
RETRIEVAL_DIR = PROJECT_ROOT


def timestamp_to_seconds(hours: str, minutes: str, seconds: str) -> float:
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def parse_asr_markdown(path: Path) -> list[dict]:
    """Parse transcript blocks formatted as [MM:SS.ss -> MM:SS.ss] text."""
    segments = []
    current = None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        match = TIMESTAMP_RE.search(raw_line)
        if match:
            if current:
                segments.append(current)
            start_minutes, start_seconds, end_minutes, end_seconds, text = match.groups()
            current = {
                "start": int(start_minutes) * 60 + float(start_seconds),
                "end": int(end_minutes) * 60 + float(end_seconds),
                "text": text.strip(),
            }
        elif current and raw_line.strip() and not raw_line.startswith("## "):
            current["text"] += " " + raw_line.strip()

    if current:
        segments.append(current)
    return segments


def parse_ocr_markdown(path: Path) -> list[dict]:
    """Parse OCR entries formatted as a timestamp followed by a code block."""
    lines = path.read_text(encoding="utf-8").splitlines()
    scenes = []
    index = 0

    while index < len(lines):
        match = OCR_TIMESTAMP_RE.search(lines[index])
        if not match:
            index += 1
            continue

        timestamp = timestamp_to_seconds(*match.groups())
        index += 1
        while index < len(lines) and not lines[index].strip():
            index += 1

        text_lines = []
        if index < len(lines) and lines[index].strip() == "```":
            index += 1
            while index < len(lines) and lines[index].strip() != "```":
                text_lines.append(lines[index])
                index += 1
            if index < len(lines):
                index += 1

        scenes.append({"timestamp": timestamp, "text": "\n".join(text_lines).strip()})

    return sorted(scenes, key=lambda scene: scene["timestamp"])


def overlap(left_start: float, left_end: float, right_start: float, right_end: float) -> bool:
    return left_start < right_end and left_end > right_start


def fuse(asr_segments: list[dict], scenes: list[dict], max_chunk_duration: float = 15.0) -> list[dict]:
    if not scenes:
        raise ValueError("No OCR scenes were found.")
    if not asr_segments:
        raise ValueError("No ASR segments were found.")

    video_end = max(segment["end"] for segment in asr_segments)
    chunks = []

    for scene_index, scene in enumerate(scenes):
        scene_start = scene["timestamp"]
        next_timestamp = (
            scenes[scene_index + 1]["timestamp"]
            if scene_index + 1 < len(scenes)
            else video_end
        )
        scene_end = max(scene_start, min(next_timestamp, video_end))

        sub_start = scene_start
        while sub_start < scene_end:
            sub_end = min(sub_start + max_chunk_duration, scene_end)
            audio_text = " ".join(
                segment["text"]
                for segment in asr_segments
                if overlap(segment["start"], segment["end"], sub_start, sub_end)
            ).strip()

            chunks.append(
                {
                    "chunk_id": len(chunks),
                    "start": round(sub_start, 3),
                    "end": round(sub_end, 3),
                    "duration": round(sub_end - sub_start, 3),
                    "ocr": scene["text"],
                    "audio": audio_text,
                }
            )
            sub_start = sub_end

    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Fuse ASR and scene OCR into retrieval chunks.")
    parser.add_argument(
        "--ocr",
        type=Path,
        default=PROJECT_ROOT / "ocr" / "scene_ocr_raw.md",
        help="Scene OCR Markdown file.",
    )
    parser.add_argument(
        "--asr",
        type=Path,
        default=PROJECT_ROOT / "result.md",
        help="Audio2Text result Markdown file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RETRIEVAL_DIR / "chunks.json",
        help="Output JSON file.",
    )
    args = parser.parse_args()

    scenes = parse_ocr_markdown(args.ocr)
    asr_segments = parse_asr_markdown(args.asr)
    chunks = fuse(asr_segments, scenes)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Created {len(chunks)} chunks: {args.output}")


if __name__ == "__main__":
    main()
