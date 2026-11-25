"""Re-score the recorded seek baseline without model inference or media."""

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from video_search.benchmark.dataset import load_dataset, number  # noqa: E402


def contains(timestamp, intervals):
    return any(start <= timestamp <= end for start, end in intervals)


def verify():
    baseline = json.loads((HERE / "baseline.json").read_text(encoding="utf-8"))
    videos, queries, fingerprints = load_dataset(ROOT / "video_deepsearch_benchmark")
    if fingerprints != baseline["labels_sha256"]:
        raise ValueError("Benchmark label files differ from the recorded baseline.")

    exclude = set(baseline["comparison_excluded_videos"])
    scores = {
        split: dict(n=0, inside=0, accepted=0, midpoint_control=dict(inside=0, accepted=0))
        for split in ("holdout", "all")
    }
    seen = set()
    with (HERE / baseline["predictions"]).open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            query_id = row["query_id"]
            query = queries.get(query_id)
            if query_id in seen or query is None or query.video_id != row["video_id"]:
                raise ValueError(f"Invalid or duplicate baseline row: {query_id}")
            seen.add(query_id)
            jump, midpoint = row["jump_seconds"], row["midpoint_seconds"]
            if any(not number(t) or not 0 <= t <= videos[query.video_id].duration for t in (jump, midpoint)):
                raise ValueError(f"Seek is outside the video: {query_id}")
            splits = ("all",) if query.video_id in exclude else ("all", "holdout")
            for split in splits:
                score = scores[split]
                score["n"] += 1
                score["inside"] += contains(jump, query.exact)
                score["accepted"] += contains(jump, query.allowed)
                score["midpoint_control"]["inside"] += contains(midpoint, query.exact)
                score["midpoint_control"]["accepted"] += contains(midpoint, query.allowed)

    if seen != set(queries):
        raise ValueError("The baseline is missing queries.")
    if scores != baseline["results"]:
        raise ValueError(f"Re-scored totals differ: {scores}")
    return scores


if __name__ == "__main__":
    for split, score in verify().items():
        print(f"{split}: {score['inside']}/{score['n']} exact, {score['accepted']}/{score['n']} accepted")
