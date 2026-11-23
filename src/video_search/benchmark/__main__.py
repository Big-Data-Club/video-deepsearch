"""Validate labels, prepare MP4s, run production search or score saved predictions."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from .dataset import LANGUAGES, load_dataset, missing_media
from .metrics import MODES, MULTI_RECALL, PRIMARY, RANKS, THRESHOLDS, summarize
from .runner import ASR_MODEL, Production, locked_job


PROJECT = Path(__file__).resolve().parents[3]
SCHEMA_VERSION = 1
MODEL_CARD = "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2"


def _validate(videos, queries):
    for lang in LANGUAGES:
        ids = {video.id for video in videos.values() if video.lang == lang}
        if ids:
            rows = [q for q in queries.values() if q.video_id in ids]
            print(f"{lang}: {len(ids)} videos, {len(rows)} queries, "
                  f"{sum(len(q.exact) for q in rows)} exact intervals; {dict(Counter(q.status for q in rows))}")
    missing = missing_media(videos)
    if missing:
        print("Missing MP4s:\n" + "\n".join(str(video.mp4) for video in missing))
    else:
        print("All selected MP4s are present.")


def _write_record(handle, record):
    handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    handle.flush()


def _evidence(row):
    keys = ("evidence_id", "start", "end", "modality", "source_rank", "text", "thumbnail_path")
    return {key: row[key] for key in keys if key in row}


def _prediction(production, query, job, mode):
    row = {"type": "prediction", "video_id": query.video_id, "query_id": query.id, "mode": mode}
    try:
        moments, timing = production.search(query.text, job, mode, RANKS[-1])
        warnings = timing["warnings"]
        return {**row, "status": "degraded" if warnings else "ok", "warnings": warnings,
                "search_seconds": timing["total"],
                "candidates": {branch: [_evidence(hit) for hit in hits]
                               for branch, hits in timing["candidates"].items()},
                "moments": [{"video_id": query.video_id if hit["video_id"] == job["id"] else hit["video_id"],
                             "start": hit["start"], "end": hit["end"], "rank_score": hit["rank_score"],
                             "modalities": hit["modalities"], "evidence": [_evidence(r) for r in hit["evidence"]]}
                            for hit in moments]}
    except Exception as error:
        return {**row, "status": "error", "error": f"{type(error).__name__}: {error}"}


def _prepare_or_run(args, videos, queries, fingerprints):
    missing = {video.id for video in missing_media(videos)}
    if missing == videos.keys():
        raise ValueError("Missing MP4s: " + ", ".join(sorted(missing)))
    production = Production(args.job_root)
    if any(v.lang == "vi" for v in videos.values()):
        print("VI results are exploratory: NVIDIA lists English as the supported language for Parakeet v2.")

    if args.command == "prepare":
        errors = []
        for video in videos.values():
            print(f"[{video.id}] Preparing Parakeet, OCR and image indexes", flush=True)
            try:
                if video.id in missing:
                    raise ValueError(f"Missing MP4: {video.mp4}")
                folder, _ = production.job(video)
                with locked_job(folder):
                    production.prepare(video, folder, lambda message: print(message, flush=True))
            except Exception as error:
                errors.append(video.id)
                print(f"[{video.id}] {type(error).__name__}: {error}", file=sys.stderr)
        return int(bool(errors))

    modes = list(dict.fromkeys(args.mode or ["combined"]))
    header = {"type": "run", "schema_version": SCHEMA_VERSION, "lang": args.lang or "all",
              "video_ids": list(videos), "labels_sha256": fingerprints, "modes": modes,
              "top_k": RANKS[-1], "asr_model": ASR_MODEL, "settings": production.settings}
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "predictions.jsonl"
    failures = 0
    with path.open("x", encoding="utf-8") as handle:
        _write_record(handle, header)
        for video in videos.values():
            print(f"[{video.id}] Searching {', '.join(modes)}", flush=True)
            try:
                if video.id in missing:
                    raise ValueError(f"Missing MP4: {video.mp4}")
                folder, digest = production.job(video)
                with locked_job(folder):
                    job, metadata = production.open(video, folder)
                    _write_record(handle, {"type": "video", "video_id": video.id, "status": "ok",
                                           "mp4_sha256": digest, "metadata": metadata})
                    for query in (q for q in queries.values() if q.video_id == video.id):
                        for mode in modes:
                            row = _prediction(production, query, job, mode)
                            _write_record(handle, row)
                            if row["status"] != "ok":
                                failures += 1
                                detail = row.get("error") or "; ".join(row["warnings"])
                                print(f"[{query.id} / {mode}] {detail}", file=sys.stderr)
            except Exception as error:
                failures += 1
                message = f"{type(error).__name__}: {error}"
                _write_record(handle, {"type": "video", "video_id": video.id, "status": "error",
                                       "error": message})
                print(f"[{video.id}] {message}", file=sys.stderr)
        _write_record(handle, {"type": "end", "status": "failed" if failures else "complete"})
    if failures:
        print(f"Run incomplete ({failures} failures). Details: {path}", file=sys.stderr)
        return 1
    _score(args.dataset, path, args.output)
    return 0


def _read_run(path):
    with path.open(encoding="utf-8-sig") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if (len(records) < 2 or any(not isinstance(row, dict) for row in records) or
            records[0].get("type") != "run" or records[0].get("schema_version") != SCHEMA_VERSION or
            records[-1] != {"type": "end", "status": "complete"}):
        raise ValueError("Expected a complete predictions.jsonl from the benchmark runner")
    header, *body, _ = records
    videos, predictions = {}, []
    for row in body:
        if row.get("type") == "prediction":
            predictions.append(row)
        elif row.get("type") == "video" and row.get("status") == "ok" and row["video_id"] not in videos:
            videos[row["video_id"]] = row
        else:
            raise ValueError("Unexpected, incomplete or duplicate run record")
    return header, videos, predictions


def _percent(value):
    return "—" if value is None else f"{value:.1%}"


def _report(result):
    source = result["run"]
    lines = ["# Video Deepsearch benchmark", "", f"ASR model `{source['asr_model']}`.",
             "Each query was run against its annotated video.",
             f"VI scores are exploratory because Parakeet v2 supports English. [NVIDIA model card]({MODEL_CARD})",
             "", "## Retrieval and temporal localization", "",
             "| Mode | Language | Breakdown | Group | Queries | R@1, tIoU ≥ 0.5 | R@8, tIoU ≥ 0.5 | Seek hit @1 | Seek hit @8 | MTGS@8 | Occurrence recall @8 (n) |",
             "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for group in result["groups"]:
        metrics = group["metrics"]
        names = (PRIMARY, "R@8, tIoU>=0.5", "SeekHit@1", "SeekHit@8", "MTGS@8", MULTI_RECALL)
        values = [_percent(metrics[name]["mean"]) for name in names]
        if metrics[MULTI_RECALL]["n"]:
            values[-1] += f" ({metrics[MULTI_RECALL]['n']})"
        label = group['group'].replace('|', r'\|')
        lines.append(f"| {group['mode']} | {group['lang']} | {group['dimension']} | {label} | {group['n']} | "
                     + " | ".join(values) + " |")
    lines.extend(["", "## R@K by tIoU threshold", "",
                  "| Mode | Language | tIoU ≥ | R@1 | R@3 | R@5 | R@8 |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for group in result["groups"]:
        if group["dimension"] == "all":
            for threshold in THRESHOLDS:
                values = [_percent(group["metrics"][f"R@{k}, tIoU>={threshold}"]["mean"]) for k in RANKS]
                lines.append(f"| {group['mode']} | {group['lang']} | {threshold} | " + " | ".join(values) + " |")
    lines.extend(["", "`summary.json` includes exact metric values, counts and scores per query.",
                  "", "## Variant pairs", ""])
    for mode in source["modes"]:
        for lang in LANGUAGES:
            pairs = [p for p in result["variants"] if p["mode"] == mode and p["lang"] == lang]
            comparable = [p for p in pairs if p["status"] == "comparable"]
            if comparable:
                both = sum(pair["both_hit"] for pair in comparable)
                lines.append(f"- {mode}, {lang.upper()} — both queries hit rank 1 at tIoU ≥ 0.5 in "
                             f"{both}/{len(comparable)} pairs ({both / len(comparable):.1%}).")
            for status in ("different_labels", "not_a_pair"):
                ids = [f"`{p['group']}`" for p in pairs if p["status"] == status]
                if ids:
                    lines.append(f"- {mode}, {lang.upper()} — {status.replace('_', ' ')} ({len(ids)}) — "
                                 + ", ".join(ids) + ".")
    return "\n".join(lines) + "\n"


def _score(dataset, path, output, lang=None, selected=()):
    header, run_videos, rows = _read_run(path)
    ids, modes = header["video_ids"], header["modes"]
    if (not ids or len(ids) != len(set(ids)) or set(run_videos) != set(ids) or
            header["lang"] not in (*LANGUAGES, "all") or header["top_k"] != RANKS[-1] or
            not modes or len(set(modes)) != len(modes) or not set(modes) <= set(MODES)):
        raise ValueError("Invalid run metadata")
    videos, queries, fingerprints = load_dataset(dataset, header["lang"], ids)
    if header["labels_sha256"] != fingerprints:
        raise ValueError("Benchmark JSON differs from the labels used by this run")
    selection = {v.id for v in videos.values() if lang in (None, "all", v.lang)}
    if selected and not set(selected) <= selection:
        raise ValueError("Requested video IDs were not run in the selected language")
    selection = set(selected) or selection
    if not selection:
        raise ValueError("No videos were run in the selected language")

    scored = summarize(videos, queries, modes, rows)
    if selection != videos.keys():
        videos = {key: video for key, video in videos.items() if key in selection}
        queries = {key: query for key, query in queries.items() if query.video_id in selection}
        scored = summarize(videos, queries, modes, (row for row in rows if row["query_id"] in queries))
    result = {"run": header, "scored_video_ids": list(videos),
              "videos": [run_videos[video_id] for video_id in videos], **scored}
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "report.md").write_text(_report(result), encoding="utf-8")
    print(f"Report: {output / 'report.md'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_help = {"validate": "Validate JSON and list missing MP4s", "prepare": "Build indexes from MP4s",
                    "run": "Run production search and score results", "score": "Score a saved run offline"}
    for name, help_text in prepare_help.items():
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--dataset", type=Path, default=PROJECT / "video_deepsearch_benchmark")
        command.add_argument("--lang", choices=("all", *LANGUAGES))
        command.add_argument("--video-id", action="append", default=[])
        if name in {"prepare", "run"}:
            command.add_argument("--job-root", type=Path, default=PROJECT / "data/benchmark/jobs")
        if name in {"run", "score"}:
            command.add_argument("--output", type=Path, required=True)
        if name == "run":
            command.add_argument("--mode", action="append", choices=MODES)
        if name == "score":
            command.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "score":
            _score(args.dataset, args.predictions, args.output, args.lang, args.video_id)
            return 0
        videos, queries, fingerprints = load_dataset(args.dataset, args.lang or "all", args.video_id)
        if args.command == "validate":
            _validate(videos, queries)
            return 0
        return _prepare_or_run(args, videos, queries, fingerprints)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
