"""Open saved evidence without importing inference models or running ingestion."""
import json
from pathlib import Path

from video_search.retrieval.vector_store import load_index

from video_search.jobs.visual_pipeline import visual_assets_for_job


def open_saved_job(folder, chunk_segments):
    folder = Path(folder)
    local = folder.name.startswith("local_")
    choices = []
    for source, prefix in (("parakeet", "parakeet_"), ("whisper", ""), ("youtube", "youtube_")):
        if local and source not in {"whisper", "parakeet"}:
            continue
        transcript = folder / f"{prefix}transcript.json"
        index = folder / f"{prefix}index.faiss"
        chunks = folder / f"{prefix}chunks.json"
        if transcript.is_file():
            complete = index.is_file() and chunks.is_file()
            choices.append((complete, index.stat().st_mtime if complete else transcript.stat().st_mtime,
                            source, prefix, transcript))
    if not choices:
        raise ValueError("No saved transcript yet. Use Resume / rebuild selected job.")
    _, _, source, prefix, transcript_path = max(choices)
    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    segments = transcript["segments"]
    if not segments:
        raise ValueError("Saved transcript is empty. Use Resume / rebuild selected job.")
    size, overlap = (20, 10) if source in {"whisper", "parakeet"} else (10, 5)
    expected = chunk_segments(segments, size=size, overlap=overlap)
    chunks, index = expected, None
    try:
        saved = json.loads((folder / f"{prefix}chunks.json").read_text(encoding="utf-8"))
        candidate = load_index(str(folder / f"{prefix}index.faiss"))
        # Compare evidence without loading the model just to inspect its configuration.
        if (len(saved) == len(expected) == candidate.ntotal and
                all(all(row.get(k) == value for k, value in want.items())
                    for row, want in zip(saved, expected))):
            chunks, index = saved, candidate
    except (OSError, ValueError, RuntimeError, TypeError, AttributeError):
        pass
    local_path = next(folder.glob("source.*"), None) if local else (
        folder / "source.mp4" if (folder / "source.mp4").is_file() else None)
    assets = visual_assets_for_job(folder)  # No full-video hashing on open.
    return {
        "id": folder.name, "folder": folder, "segments": segments, "chunks": chunks,
        "index": index, "overlength": None,
        "transcript_source": source,
        "transcript_label": "Local Parakeet v2" if source == "parakeet" else "Groq Whisper" if source == "whisper" else
                            f"YouTube {transcript.get('source', 'subtitle')} ({transcript.get('language', '?')})",
        "chunk_size": size, "chunk_overlap": overlap,
        "summary_path": folder / f"{prefix}summary.txt",
        "source_type": "local" if local else "youtube", "local_video_path": local_path,
        "device": "loaded on first search", "precision": "not loaded",
        "visual_assets": assets, "visual_error": None,
    }


def ensure_text_index(video, retrieval):
    """Validate model compatibility only when a semantic search actually needs it."""
    model = retrieval.model
    name, precision = model[0].auto_model.name_or_path, str(model[0].auto_model.dtype)
    index, chunks = video["index"], video["chunks"]
    if (index is None or index.d != model.get_embedding_dimension() or
            index.ntotal != len(chunks) or
            any(row.get("embedding_model") != name or row.get("embedding_precision") != precision
                for row in chunks)):
        chunks = [{**row, "embedding_model": name, "embedding_precision": precision} for row in chunks]
        index = retrieval.build_index(chunks)
        prefix = {"youtube": "youtube_", "parakeet": "parakeet_"}.get(video["transcript_source"], "")
        retrieval.save_database(index, chunks, str(video["folder"] / f"{prefix}index.faiss"),
                                str(video["folder"] / f"{prefix}chunks.json"))
        video.update(index=index, chunks=chunks)
    video.update(device=str(model.device), precision=precision)
