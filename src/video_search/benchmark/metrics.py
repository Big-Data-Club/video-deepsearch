"""Score ranked moments and aggregate comparable query groups."""

from collections import defaultdict
from statistics import mean

from .dataset import interval, number


MODES = ("combined", "text", "speech", "ocr", "visual")
RANKS = (1, 3, 5, 8)
THRESHOLDS = (0.3, 0.5, 0.7)
PRIMARY = "R@1, tIoU>=0.5"
MULTI_RECALL = "OccurrenceRecall@8, tIoU>=0.5"


def _merge(spans):
    merged = []
    for start, end in sorted(spans):
        if start == end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((start, end))
    return merged


def _overlap(left, right):
    return max(0, min(left[1], right[1]) - max(left[0], right[0]))


def _length(spans):
    return sum(end - start for start, end in spans)


def _iou(left, right):
    overlap = _overlap(left, right)
    return overlap / (_length((left, right)) - overlap)


def _mtgs(predicted, exact):
    predicted, exact = _merge(predicted), _merge(exact)
    overlap = sum(_overlap(p, g) for p in predicted for g in exact)
    return overlap / (_length(predicted) + _length(exact) - overlap)


def _matched_occurrences(ious):
    # Find an augmenting path whenever a prediction can free a label via reassignment.
    matched = {}

    def match(prediction, visited):
        for label, iou in enumerate(ious[prediction]):
            if iou < 0.5 or label in visited:
                continue
            visited.add(label)
            if label not in matched or match(matched[label], visited):
                matched[label] = prediction
                return True
        return False

    return sum(match(prediction, set()) for prediction in range(len(ious)))


def score_query(query, moments):
    if not isinstance(moments, list) or len(moments) > RANKS[-1]:
        raise ValueError(f"{query.id}: expected a ranked list of at most {RANKS[-1]} moments")
    spans, ious, seeks = [], [], []
    for moment in moments:
        span = interval(moment, "start", "end", point=True)
        if moment["video_id"] == query.video_id:
            spans.append(span)
            ious.append([_iou(span, target) for target in query.exact])
            seeks.append(any(start <= span[0] <= end for start, end in query.allowed))
        else:
            ious.append([0] * len(query.exact))
            seeks.append(False)
    scores = {
        f"R@{k}, tIoU>={threshold}": int(any(max(row) >= threshold for row in ious[:k]))
        for k in RANKS for threshold in THRESHOLDS
    }
    scores.update({f"SeekHit@{k}": int(any(seeks[:k])) for k in (1, RANKS[-1])})
    scores["MTGS@8"] = _mtgs(spans, query.exact)
    scores[MULTI_RECALL] = (
        _matched_occurrences(ious) / len(query.exact) if len(query.exact) > 1 else None
    )
    return scores


def summarize(videos, queries, modes, rows):
    expected = {(query_id, mode) for query_id in queries for mode in modes}
    results, groups, variants = {}, defaultdict(list), defaultdict(list)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected an object for each prediction record")
        key = row.get("query_id"), row.get("mode")
        if key not in expected or key in results:
            raise ValueError(f"Unexpected or duplicate prediction record: {key}")
        query = queries[key[0]]
        seconds = row.get("search_seconds")
        if (row.get("video_id") != query.video_id or row.get("status") != "ok" or
                row.get("warnings") or not number(seconds) or seconds < 0):
            raise ValueError(f"Incomplete or invalid prediction record: {key}")
        scores = score_query(query, row["moments"])
        results[key] = scores
        lang = videos[query.video_id].lang
        labels = (("all", "all"), ("style", query.style), ("difficulty", query.difficulty),
                  ("annotation", query.status), ("modality_set", "+".join(query.modalities)))
        for dimension, value in labels:
            groups[key[1], lang, dimension, value].append(scores)
        if query.variant:
            variants[key[1], lang, query.variant].append(query)
    missing = expected - results.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} prediction records, e.g. {min(missing)}")

    aggregates = []
    for (mode, lang, dimension, value), scores in sorted(groups.items()):
        metrics = {}
        for metric in scores[0]:
            values = [row[metric] for row in scores if row[metric] is not None]
            metrics[metric] = {"n": len(values), "mean": mean(values) if values else None}
        aggregates.append({"mode": mode, "lang": lang, "dimension": dimension,
                           "group": value, "n": len(scores), "metrics": metrics})

    pairs = []
    for (mode, lang, group), members in sorted(variants.items()):
        same_labels = len({(q.video_id, tuple(sorted(q.exact))) for q in members}) == 1
        comparable = len(members) == 2 and same_labels
        pairs.append({"mode": mode, "lang": lang, "group": group,
                      "query_ids": [q.id for q in members],
                      "status": "comparable" if comparable else
                      "different_labels" if len(members) == 2 else "not_a_pair",
                      "both_hit": all(results[q.id, mode][PRIMARY] for q in members)
                      if comparable else None})
    return {"groups": aggregates, "variants": pairs,
            "queries": [{"query_id": query_id, "mode": mode, "metrics": scores}
                        for (query_id, mode), scores in sorted(results.items())]}
