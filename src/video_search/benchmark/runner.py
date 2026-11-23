"""Adapt the production pipeline to isolated MP4 benchmark jobs."""

from contextlib import contextmanager
import json
from pathlib import Path


ASR_MODEL = "nvidia/parakeet-tdt-0.6b-v2"


@contextmanager
def locked_job(folder):
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / ".benchmark.lock"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError as error:
        raise RuntimeError(f"Benchmark job is in use: {folder}. If a run crashed, check the job before removing {lock.name}.") from error
    try:
        yield
    finally:
        lock.unlink()


class Production:
    def __init__(self, job_root):
        from video_search import pipeline
        from video_search.embeddings.visual_search import VisualConfig

        if pipeline.PARAKEET_MODEL != ASR_MODEL:
            raise RuntimeError("The production Parakeet model differs from the benchmark model.")
        self.pipeline = pipeline
        self.job_root = Path(job_root).resolve()
        self.settings = pipeline.SETTINGS
        frame_settings = self.settings.get("frames", {})
        interval = (frame_settings.get("mse_interval_seconds", 5.0)
                    if frame_settings.get("backend") == "opencv_mse"
                    else frame_settings.get("interval_seconds", 2.0))
        self.visual = VisualConfig(interval_seconds=float(interval), ocr_enabled=True)

    def job(self, source):
        from video_search.embeddings.visual_search import source_fingerprint

        digest = source_fingerprint(source.mp4)
        return self.job_root / digest / f"local_{source.id}", digest

    def prepare(self, source, folder, progress):
        job = self.pipeline.process_video(
            folder.name, groq_key=None, transcript_source="parakeet", progress=progress,
            local_video_path=source.mp4.resolve(), visual_enabled=True,
            visual_interval=self.visual.interval_seconds, visual_ocr=True, job_root=folder.parent,
        )
        if not job["visual_assets"]:
            raise RuntimeError(job["visual_error"] or "Visual/OCR indexing produced no assets")

    def open(self, source, folder):
        from video_search.embeddings.visual_search import expected_manifest, manifest_compatible

        job = self.pipeline.open_saved_job(folder, self.pipeline.chunk_segments)
        transcript = json.loads((folder / "parakeet_transcript.json").read_text(encoding="utf-8"))
        assets = job["visual_assets"]
        if job["transcript_source"] != "parakeet" or transcript.get("model") != ASR_MODEL:
            raise ValueError("Run prepare to build the benchmark Parakeet transcript")
        if job["index"] is None or not assets:
            raise ValueError("Run prepare to build missing or invalid text, OCR and image indexes")
        expected = expected_manifest(source.mp4, self.visual, assets["metadata"].get("text_model"))
        if not manifest_compatible(assets["manifest"], expected):
            raise ValueError("Run prepare to rebuild the visual index for the current configuration")

        retrieval = self.pipeline.get_retrieval()
        self.pipeline.ensure_text_index(job, retrieval)
        first_chunk = job["chunks"][0]
        metadata = {"visual": assets["metadata"], "asr_device": transcript.get("device"),
                    "asr_segments": len(job["segments"]), "chunk_size": job["chunk_size"],
                    "chunk_overlap": job["chunk_overlap"], "embedding_model": first_chunk["embedding_model"],
                    "embedding_precision": first_chunk["embedding_precision"], "embedding_device": job["device"],
                    "reranker_backend": retrieval.RERANKER_BACKEND, "reranker_model": retrieval.RERANKER_MODEL}
        return job, metadata

    def search(self, query, job, mode, top_k):
        return self.pipeline.combined_search(query, job, mode=mode, top_k=top_k, trace=True)
