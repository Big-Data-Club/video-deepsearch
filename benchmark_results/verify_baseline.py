"""Re-score the recorded seek + clip-cutting baseline without model inference or media."""

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from video_search.benchmark.dataset import load_dataset, number  # noqa: E402
from video_search.benchmark.metrics import score_query  # noqa: E402


def contains(timestamp, intervals):
    return any(start <= timestamp <= end for start, end in intervals)


def verify():
    baseline = json.loads((HERE / "baseline.json").read_text(encoding="utf-8"))
    videos, queries, fingerprints = load_dataset(ROOT / "video_deepsearch_benchmark")
    if fingerprints != baseline["labels_sha256"]:
        raise ValueError("Benchmark label files differ from the recorded baseline.")

    exclude = set(baseline["comparison_excluded_videos"])
    scores = {
        split: dict(
            n=0,
            inside=0,
            accepted=0,
            midpoint_control=dict(inside=0, accepted=0),
            clips=dict(
                r1_iou03=0,
                r1_iou05=0,
                r1_iou07=0,
                r8_iou05=0,
                seek_hit1=0,
                seek_hit8=0,
            ),
        )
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
            dur = videos[query.video_id].duration
            jump, midpoint = row["jump_seconds"], row["midpoint_seconds"]
            c_start, c_end = row["clip_start"], row["clip_end"]
            if any(not number(t) or not 0 <= t <= dur for t in (jump, midpoint, c_start, c_end)):
                raise ValueError(f"Timestamp is outside the video: {query_id}")
            if not c_start < c_end:
                raise ValueError(f"Invalid Rank-1 clip interval: {query_id}")
            moments = [{"video_id": query.video_id, **m} for m in row["moments"]]
            if not moments or (moments[0]["start"], moments[0]["end"]) != (c_start, c_end):
                raise ValueError(f"Rank-1 moment disagrees with clip_start/clip_end: {query_id}")
            q_metrics = score_query(query, moments)

            splits = ("all",) if query.video_id in exclude else ("all", "holdout")
            for split in splits:
                score = scores[split]
                score["n"] += 1
                score["inside"] += contains(jump, query.exact)
                score["accepted"] += contains(jump, query.allowed)
                score["midpoint_control"]["inside"] += contains(midpoint, query.exact)
                score["midpoint_control"]["accepted"] += contains(midpoint, query.allowed)
                score["clips"]["r1_iou03"] += int(q_metrics["R@1, tIoU>=0.3"])
                score["clips"]["r1_iou05"] += int(q_metrics["R@1, tIoU>=0.5"])
                score["clips"]["r1_iou07"] += int(q_metrics["R@1, tIoU>=0.7"])
                score["clips"]["r8_iou05"] += int(q_metrics["R@8, tIoU>=0.5"])
                score["clips"]["seek_hit1"] += int(q_metrics["SeekHit@1"])
                score["clips"]["seek_hit8"] += int(q_metrics["SeekHit@8"])

    if seen != set(queries):
        raise ValueError("The baseline is missing queries.")
    if scores != baseline["results"]:
        raise ValueError(f"Re-scored totals differ: {scores}")
    return scores


if __name__ == "__main__":
    for split, score in verify().items():
        n = score["n"]
        clips = score["clips"]
        print(
            f"{split} ({n}): jump {score['inside']}/{n} ({score['inside']/n*100:.1f}%) exact, "
            f"{score['accepted']}/{n} ({score['accepted']/n*100:.1f}%) accepted | "
            f"clips R@1(.5)={clips['r1_iou05']}/{n} ({clips['r1_iou05']/n*100:.1f}%), "
            f"R@1(.3)={clips['r1_iou03']}/{n} ({clips['r1_iou03']/n*100:.1f}%), "
            f"R@8(.5)={clips['r8_iou05']}/{n} ({clips['r8_iou05']/n*100:.1f}%), "
            f"SeekHit@1={clips['seek_hit1']}/{n} ({clips['seek_hit1']/n*100:.1f}%)"
        )
