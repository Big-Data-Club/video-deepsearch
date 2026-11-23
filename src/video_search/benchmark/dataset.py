"""Load and validate the annotated benchmark without importing models."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re


LANGUAGES = ("vi", "en")
MODALITIES = {"speech", "ocr", "visual"}
STYLES = {"short_keyword", "keyword", "question", "visual_desc", "paraphrase"}
Span = tuple[float, float]


@dataclass(frozen=True)
class Video:
    id: str
    lang: str
    duration: float
    mp4: Path


@dataclass(frozen=True)
class Query:
    id: str
    video_id: str
    text: str
    style: str
    difficulty: str
    modalities: tuple[str, ...]
    variant: str | None
    status: str
    exact: tuple[Span, ...]
    allowed: tuple[Span, ...]


def number(value):
    return type(value) in (int, float) and isfinite(value)


def interval(row, start="start_sec", end="end_sec", *, point=False):
    a, b = row[start], row[end]
    if not (number(a) and number(b) and 0 <= a <= b and (point or a < b)):
        raise ValueError(f"Invalid interval [{a}, {b}]")
    return a, b


def _read_list(path, fingerprints):
    raw = path.read_bytes()
    fingerprints["/".join(path.parts[-2:])] = sha256(raw).hexdigest()
    rows = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected a JSON array of objects in {path}")
    return rows


def _query(row, lang, videos):
    video = videos[row["video_id"]]
    query_id, text = row["query_id"], row["query"]
    if (not isinstance(query_id, str) or not query_id.strip() or
            not isinstance(text, str) or not text.strip() or
            row["query_lang"] != lang or video.lang != lang):
        raise ValueError("Invalid query ID, text or language")
    pairs = row["all_intervals"]
    if not isinstance(pairs, list) or not pairs or len(pairs) != row["num_occurrences"]:
        raise ValueError("Occurrence count disagrees with all_intervals")
    exact = tuple(interval(pair["exact"]) for pair in pairs)
    allowed = tuple(interval(pair["allowed"]) for pair in pairs)
    if any(not (c <= a < b <= d <= video.duration) for (a, b), (c, d) in zip(exact, allowed)):
        raise ValueError("Expected exact inside allowed, within video duration")
    if (exact[0] != interval(row["exact_interval"]) or
            allowed[0] != interval(row["allowed_interval"])):
        raise ValueError("Legacy intervals disagree with the first occurrence")
    modalities = row["target_modality"]
    variant = row["variant_group"]
    status = row["status"]
    if (not isinstance(modalities, list) or not modalities or not set(modalities) <= MODALITIES or
            len(set(modalities)) != len(modalities) or row["query_style"] not in STYLES or
            row["difficulty"] not in {"easy", "medium", "hard"} or
            (variant is not None and (not isinstance(variant, str) or not variant.strip())) or
            not isinstance(status, str) or not status.strip()):
        raise ValueError("Invalid query annotations")
    return Query(query_id, video.id, text, row["query_style"], row["difficulty"],
                 tuple(sorted(modalities)), variant, status, exact, allowed)


def load_dataset(root, lang="all", video_ids=()):
    root = Path(root)
    videos, queries, fingerprints = {}, {}, {}
    for language in LANGUAGES if lang == "all" else (lang,):
        folder = root / language
        for row in _read_list(folder / f"videos_{language}.json", fingerprints):
            video_id, duration = row.get("video_id"), row.get("duration_sec")
            if (not isinstance(video_id, str) or not re.fullmatch(fr"{language}_[0-9]+", video_id) or
                    video_id in videos or not number(duration) or duration <= 0 or
                    row.get("language") != language):
                raise ValueError(f"Invalid or duplicate video metadata: {video_id!r}")
            videos[video_id] = Video(video_id, language, duration, folder / "videos" / f"{video_id}.mp4")
        for row in _read_list(folder / f"queries_{language}.json", fingerprints):
            try:
                query = _query(row, language, videos)
                if query.id in queries:
                    raise ValueError("Duplicate query ID")
                queries[query.id] = query
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{language} query {row.get('query_id')!r}: {error}") from error

    unknown = set(video_ids) - videos.keys()
    if unknown:
        raise ValueError(f"Unknown video IDs for --lang {lang}: {', '.join(sorted(unknown))}")
    if video_ids:
        videos = {key: video for key, video in videos.items() if key in video_ids}
        queries = {key: query for key, query in queries.items() if query.video_id in videos}
    counts = Counter(query.video_id for query in queries.values())
    if not videos or videos.keys() - counts.keys():
        raise ValueError("Each selected video must have at least one query")
    return videos, queries, fingerprints


def missing_media(videos):
    return [video for video in videos.values() if not video.mp4.is_file() or not video.mp4.stat().st_size]
