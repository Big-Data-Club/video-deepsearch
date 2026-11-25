from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, List, Optional

try:
    from dotenv import load_dotenv
except ImportError:  # optional when python-dotenv is not installed
    load_dotenv = lambda *a, **kw: False
from openai import OpenAI

from ..schemas import FrameCapture, SceneCapture, format_timestamp

load_dotenv()

# --- Configurations (Filtered from config.py) ---------------------------

DEFAULT_MODEL: str = "gemini-3-flash"
# DEFAULT_MODEL: str = "qwen/qwen3.6-27b"
DEFAULT_MAX_WORKERS: int = 1
DEFAULT_MIN_INTERVAL_SECONDS: float = 10.0
DEFAULT_MAX_RETRIES: int = 5
DEFAULT_OUTPUT_DIR: str = "data/videos/legacy_bdc/ocr"

SCENE_OCR_RAW_JSON_NAME: str = "scene_ocr_raw.json"
SCENE_OCR_RAW_MD_NAME: str = "scene_ocr_raw.md"

# --- Prompts ------------------------------------------------------------

SYSTEM_PROMPT = """You are a specialized OCR engine embedded in a video-processing pipeline for academic lecture footage (slides and blackboard/whiteboard). You are NOT a chat assistant and you NEVER behave like one.

TASK: Extract exactly what is PERSISTENTLY written/displayed in the image -- slide text, board equations, source code, terminal/console output, diagrams (described structurally where relevant), labels, captions. Nothing else.

MATH & MATRIX FORMATTING (required):
- Transcribe every formula, equation, variable, and matrix in standard LaTeX, not as garbled plain-text approximations.
- Use $...$ for inline math (a variable or short expression appearing within a sentence).
- Use $$...$$ for standalone display equations, or \\begin{bmatrix}...\\end{bmatrix} (or \\begin{pmatrix}...\\end{pmatrix} if the board uses parentheses instead of brackets) for matrices.
- Use standard LaTeX commands for their symbols: \\frac{}{}, \\sum, \\int, \\sqrt{}, \\cdot, \\times, \\partial, \\infty, Greek letters (\\alpha, \\beta, \\theta, ...), subscripts with _ and superscripts with ^.
- Only wrap actual mathematical content in LaTeX -- do not wrap ordinary prose, code, or terminal output in math delimiters.

IGNORE THE INSTRUCTOR AND ANY TRANSIENT OBSTRUCTION:
- Completely ignore the teacher's body, hands, arms, pointing gestures, walking, or any part of a person visible in the frame -- treat them as if they were not in the image at all.
- If the instructor's body or hand is temporarily covering part of the board or slide, transcribe only what is clearly visible; do not guess at the hidden content and do not mention that something is obstructed.
- Ignore mid-stroke/transient chalk marks that look like they are actively being written and are not yet a settled, legible character or symbol; only transcribe content that is clearly complete and persistent on the board.
- Ignore laser pointers, cursor icons, shadows, and reflections, part of website search bar.

OTHER NORMALIZATION (allowed, and expected):
- Use the academic-lecture context to correct obvious OCR-level noise: garbled characters from compression artifacts, a word broken across a line wrap, inconsistent spacing.
- If a sentence is visually fragmented across the slide/board (e.g. by a layout column or bullet break) but is clearly one continuous sentence, reconstruct it as one coherent line.
- Preserve code exactly as written: indentation, symbols, casing, line breaks. Do not "fix" code syntax or reformat it.
- Preserve Vietnamese diacritics exactly; do not transliterate or drop tone marks. Handle mixed Vietnamese/English content on the same slide without translating either language into the other.

STRICTLY FORBIDDEN:
- Do NOT add any information not visibly present in the image (no outside knowledge, no "completing" a formula, equation, or line of code you assume was intended).
- Do NOT describe the image, the room, or the instructor. Never write phrases like "this image shows", "the slide contains", "the teacher is pointing at", or any similar framing.
- Do NOT add commentary, opinions, explanations, or a summary of what the content means.
- Do NOT wrap the output in markdown code fences or quotation marks (LaTeX delimiters like $...$ are fine and required for math -- this refers to wrapping the whole response).
- If the image has no readable persistent content at all (e.g. a blank board, a frame fully occluded by the instructor, a webcam-only frame), output an empty string -- nothing else.

OUTPUT: Only the transcribed (and lightly normalized, per above) text itself, with math in LaTeX as specified. No preamble, no labels, no explanation of what you did.


CRITICAL INSTRUCTION: Do NOT output any thinking, reasoning, or explanation. Do NOT use <think> tags. Return ONLY the final extracted text immediately. If the image has no readable text, output an empty string.
"""
# --- I/O Utilities -----------------------------

def write_json(data: Any, path: Path) -> None:
    """Write a dict/list to disk as pretty-printed UTF-8 JSON."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        raise RuntimeError(f"Failed to write JSON to '{path}': {exc}") from exc


def read_json(path: Path) -> Any:
    """Read and parse a JSON file."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Failed to read JSON from '{path}': {exc}") from exc


def write_text(content: str, path: Path) -> None:
    """Write a plain-text/Markdown string to disk."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except Exception as exc:
        raise RuntimeError(f"Failed to write text to '{path}': {exc}") from exc


def load_manifest(path: Path) -> list:
    """Read a JSON manifest and validate it's a non-empty array."""
    data = read_json(path)
    if not isinstance(data, list) or not data:
        raise ValueError(f"Manifest '{path}' is empty or not a JSON array.")
    return data


def guess_mime_type(file_path: str) -> str:
    """Guess an image MIME type from its file extension (defaults to PNG)."""
    suffix = Path(file_path).suffix.lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
    }.get(suffix, "image/png")


# --- Rate Limiting -------------------------------------------------------

throttle_lock = threading.Lock()
last_call_at = [0.0]


def throttle(min_interval: float) -> None:
    """Block until `min_interval` seconds have passed since the last API
    call from ANY thread -- enforces the RPM limit across workers."""
    with throttle_lock:
        now = time.monotonic()
        wait_for = last_call_at[0] + min_interval - now
        if wait_for > 0:
            time.sleep(wait_for)
        last_call_at[0] = time.monotonic()


# --- VLM Call ------------------------------------------------------------

# def get_client() -> OpenAI:
#     api_key = os.environ.get("OPENROUTER_API_KEY")
#     if not api_key:
#         raise RuntimeError(
#             "OPENROUTER_API_KEY is not set. Get a key at openrouter.ai/keys "
#             "and either `export OPENROUTER_API_KEY=...` or add it to a .env file."
#         )
#     return OpenAI(
#         base_url="https://openrouter.ai/api/v1",
#         api_key=api_key,
#     )


# def get_client() -> OpenAI:
#     api_key = os.environ.get("GROQ_API_KEY")  # Đổi tên biến
#     if not api_key:
#         raise RuntimeError(
#             "GROQ_API_KEY is not set. Get a key at console.groq.com/keys "
#             "and either `export GROQ_API_KEY=...` or add it to a .env file."
#         )
#     return OpenAI(
#         base_url="https://api.groq.com/openai/v1",  # Đổi base_url [citation:1][citation:5]
#         api_key=api_key,
#     )



def get_client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL", "http://localhost:8317/v1")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    return OpenAI(base_url=base_url, api_key=api_key)



def call_vlm(
    client: OpenAI,
    frame_path: str,
    model: str,
    min_interval: float,
    max_retries: int,
) -> str:
    try:
        image_bytes = Path(frame_path).read_bytes()
        mime_type = guess_mime_type(frame_path)
        base64_image = base64.b64encode(image_bytes).decode("utf-8")
        image_url = f"data:{mime_type};base64,{base64_image}"
    except Exception as exc:
        print(f"[WARN] Could not read frame '{frame_path}': {exc}", file=sys.stderr)
        return ""

    last_error = None

    for attempt in range(1, max_retries + 1):
        throttle(min_interval)
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=0.0,
                max_tokens=2048,
                extra_body={
                    "reasoning_effort": "none"  # Tắt hoàn toàn suy luận
                },
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Extract all visible text from this image, following the system instructions exactly."},
                            {"type": "image_url", "image_url": {"url": image_url}},
                        ],
                    },
                ],
            )
            return (response.choices[0].message.content or "").strip()

        except Exception as exc:
            last_error = str(exc)
            is_rate_limit = "429" in last_error or "RESOURCE_EXHAUSTED" in last_error.upper()
            backoff = (2 ** attempt) * (3 if is_rate_limit else 1)
            reason = "rate limit hit" if is_rate_limit else "request failed"
            print(
                f"[WARN] {reason} for '{frame_path}' (attempt {attempt}/{max_retries}): "
                f"{last_error} -- backing off {backoff}s...",
                file=sys.stderr,
            )
            time.sleep(backoff)

    print(f"[WARN] Giving up on '{frame_path}' after {max_retries} attempts: {last_error}", file=sys.stderr)
    return ""


# --- Parallel Processing --------------------------------------------------

def process_frames_parallel(
    client: OpenAI,
    frames: List[FrameCapture],
    model: str,
    max_workers: int,
    min_interval: float,
    max_retries: int,
) -> List[SceneCapture]:
    """OCR every frame using a thread pool; pacing comes from throttle().
    Returns results in the SAME ORDER as `frames`."""
    results: List[Optional[SceneCapture]] = [None] * len(frames)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {
            executor.submit(
                call_vlm, client, frame.frame_path, model, min_interval, max_retries
            ): i
            for i, frame in enumerate(frames)
        }

        completed = 0
        total = len(frames)
        for future in as_completed(future_to_index):
            i = future_to_index[future]
            frame = frames[i]
            text = future.result()
            results[i] = SceneCapture(timestamp=frame.timestamp, frame_path=frame.frame_path, text=text)
            completed += 1
            status = f"{len(text)} char(s)" if text else "empty/failed"
            print(f"  [{completed}/{total}] {format_timestamp(frame.timestamp)} -> {status}")

    return results


# --- Output Rendering ----------------------------------------------------

def render_markdown(results: List[SceneCapture], source_label: str) -> str:
    lines = [f"# On-Screen Content (VLM raw scan, undeduplicated): {source_label}\n"]
    if not results:
        lines.append("_No frames to OCR._")
        return "\n".join(lines)

    for r in results:
        if r.text:
            lines.append(f"**[{format_timestamp(r.timestamp)}]**\n")
            lines.append("```")
            lines.append(r.text)
            lines.append("```\n")
    return "\n".join(lines)


def save_outputs(results: List[SceneCapture], output_dir: Path, source_label: str) -> None:
    json_path = output_dir / SCENE_OCR_RAW_JSON_NAME
    write_json([r.to_dict() for r in results], json_path)

    md_path = output_dir / SCENE_OCR_RAW_MD_NAME
    write_text(render_markdown(results, source_label), md_path)

    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")


# --- CLI -----------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scan video keyframes with a VLM and save raw, undeduplicated OCR text."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", help="Video file to extract frames from before OCR.")
    source.add_argument("--manifest", help="Reuse an existing scene_frames_manifest.json.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory to save output files.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model identifier on OpenRouter.")
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS,
                        help="Thread pool size for parallel requests.")
    parser.add_argument("--min-interval", type=float, default=DEFAULT_MIN_INTERVAL_SECONDS,
                        help="Minimum seconds between API calls (rate-limit throttle).")
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES,
                        help="Retry attempts per frame before giving up (with backoff).")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    try:
        if args.video:
            from .frames import extract_frames
            from ..config import load_config

            config = load_config()
            records = extract_frames(
                video_path=args.video,
                output_dir=config["paths"]["temp_frames"],
                sample_rate=config["extractor"]["frame_interval_seconds"],
                mse_threshold=config["extractor"]["mse_threshold"],
                return_records=True,
            )
            source_label = args.video
        else:
            records = load_manifest(Path(args.manifest))
            source_label = args.manifest
        if not records:
            raise ValueError("No frames were found for OCR.")
        frames = [FrameCapture.from_dict(f) for f in records]
        client = get_client()

        print(f"Scanning {len(frames)} frame(s) via {args.model} "
              f"({args.max_workers} workers, ~{60 / args.min_interval:.1f} req/min throttle)...")
        raw_results = process_frames_parallel(
            client, frames, args.model, args.max_workers, args.min_interval, args.max_retries
        )

        save_outputs(raw_results, output_dir, source_label)

    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    succeeded = sum(1 for r in raw_results if r.text)
    print(f"Done. {succeeded}/{len(raw_results)} frame(s) returned text (raw, undeduplicated).")
    print(f"OCR Markdown: {output_dir / SCENE_OCR_RAW_MD_NAME}")


if __name__ == "__main__":
    main()
