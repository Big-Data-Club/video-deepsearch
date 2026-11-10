"""Original regex/Levenshtein rules with timestamps retained on merged rows."""
import re

def filter_records(records, settings):
    result = []
    for record in records:
        row = dict(record)
        if row.get("confidence") is not None and row["confidence"] < settings.get("min_confidence", .5):
            continue
        if settings.get("regex_enabled", True):
            row["text"] = "\n".join(line.strip() for line in row["text"].splitlines()
                if line.strip() and not (len(line.strip()) > 10 and re.match(r"^[0-9.%%\s]+$", line.strip())))
        if not row["text"].strip():
            continue
        occurrence = {key: row[key] for key in ("frame_id", "start", "end", "thumbnail_path")}
        row["occurrences"] = [occurrence]
        if result and settings.get("dedup_enabled", False):
            import Levenshtein
            if Levenshtein.ratio(result[-1]["text"], row["text"]) >= settings.get("similarity_threshold", .85):
                result[-1]["occurrences"].append(occurrence)
                continue
        row["chunk_id"] = len(result)
        result.append(row)
    return result

def expand_occurrences(records):
    return [{**row, **occurrence} for row in records
            for occurrence in row.get("occurrences", [{key: row[key] for key in
                ("frame_id", "start", "end", "thumbnail_path")}])]
