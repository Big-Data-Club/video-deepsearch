import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video_search.benchmark import __main__ as cli
from video_search.benchmark.dataset import Query
from video_search.benchmark.metrics import MULTI_RECALL, PRIMARY, score_query


def moment(start, end, video_id="en_01"):
    return {"video_id": video_id, "start": start, "end": end}


class MetricTests(unittest.TestCase):
    def test_ranking_point_boundaries_and_wrong_source(self):
        q = Query("en_q1", "en_01", "example", "keyword", "easy", ("visual",), None,
                  "user_verified", ((10, 20),), ((8, 22),))
        points = score_query(q, [moment(8, 8), moment(20, 24), moment(10, 20)])
        self.assertEqual(points["SeekHit@1"], 1)
        self.assertEqual(points[PRIMARY], 0)
        self.assertEqual(points["R@3, tIoU>=0.7"], 1)
        self.assertAlmostEqual(points["MTGS@8"], 10 / 14)
        self.assertIsNone(points[MULTI_RECALL])
        for predictions in ([], [moment(10, 20, "wrong_video")]):
            scores = score_query(q, predictions)
            self.assertEqual(scores["MTGS@8"], 0)
            self.assertEqual(scores["SeekHit@8"], 0)
        self.assertEqual(score_query(q, [moment(20, 25)])[PRIMARY], 0)
        self.assertEqual(score_query(q, [moment(10, 80)])[PRIMARY], 0)
        self.assertEqual(score_query(q, [moment(10, 15)])[PRIMARY], 1)

    def test_occurrences_use_one_to_one_matching_and_mtgs_uses_union(self):
        q = Query("en_q2", "en_01", "again", "keyword", "easy", ("speech",), None,
                  "user_verified", ((0, 10), (5, 15)), ((0, 10), (5, 15)))
        self.assertEqual(score_query(q, [moment(0, 8)] * 3)[MULTI_RECALL], 0.5)
        scores = score_query(q, [moment(0, 15), moment(0, 8)])
        self.assertEqual(scores[MULTI_RECALL], 1)
        self.assertEqual(scores["MTGS@8"], 1)

    def test_production_speech_mode_preserves_ranking_when_traced(self):
        from video_search.jobs.visual_pipeline import combined_search

        def hybrid_search(query, video, top_k):
            return [{"chunk_id": 2, "start": 5, "end": 15, "text": "word"}], {}

        def unexpected(*args, **kwargs):
            self.fail("Speech-only search should use just the supplied hybrid search")

        args = ("word", {"id": "local_en_01"}, "speech", 8,
                unexpected, hybrid_search, unexpected, unexpected)
        ordinary, timings = combined_search(*args)
        traced, trace = combined_search(*args, trace=True)
        self.assertEqual(traced, ordinary)
        self.assertNotIn("candidates", timings)
        self.assertEqual(trace["warnings"], [])
        self.assertEqual(trace["candidates"]["speech"][0]["evidence_id"], "speech_2")
        self.assertEqual(trace["candidates"]["ocr"], [])


class StubProduction:
    settings = {"stub": True}
    warnings = []

    def __init__(self, job_root):
        self.job_root = job_root

    def job(self, source):
        return self.job_root / source.id, "media-hash"

    def prepare(self, source, folder, progress):
        (folder / "ready").touch()

    def open(self, source, folder):
        if not (folder / "ready").is_file():
            raise RuntimeError("No index")
        return {"id": f"local_{source.id}"}, {}

    def search(self, query, job, mode, top_k):
        assert query == "Example" and top_k == 8
        hit = {**moment(10, 20, job["id"]), "rank_score": 1.0, "modalities": ["visual"], "evidence": []}
        return [hit], {"warnings": self.warnings, "total": 0.01, "candidates": {"visual": [hit]}}


class CliTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        folder = self.root / "en"
        (folder / "videos").mkdir(parents=True)
        (folder / "videos/en_01.mp4").write_bytes(b"test source")
        (folder / "videos_en.json").write_text(json.dumps([
            {"video_id": "en_01", "duration_sec": 30, "language": "en"}]), encoding="utf-8")
        self.exact = {"start_sec": 10, "end_sec": 20}
        self.query = {"video_id": "en_01", "query_id": "en_q1", "query": "Example", "query_lang": "en",
                      "query_style": "question", "difficulty": "easy", "status": "user_verified",
                      "target_modality": ["visual"], "variant_group": None, "num_occurrences": 1,
                      "exact_interval": self.exact, "allowed_interval": self.exact,
                      "all_intervals": [{"exact": self.exact, "allowed": self.exact}]}
        self.labels = folder / "queries_en.json"
        self.labels.write_text(json.dumps([self.query]), encoding="utf-8")
        self.output, self.replay = self.root / "run", self.root / "replayed"
        self.job_root = self.root / "jobs"
        patcher = patch.object(cli, "Production", StubProduction)
        patcher.start()
        self.addCleanup(patcher.stop)

    def invoke(self, command, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            result = cli.main([command, "--dataset", str(self.root), *map(str, args)])
        return result, stdout.getvalue() + stderr.getvalue()

    def test_validate_prepare_run_score_round_trip(self):
        self.assertEqual(self.invoke("validate", "--lang", "en")[0], 0)
        self.assertEqual(self.invoke("prepare", "--lang", "en", "--job-root", self.job_root)[0], 0)
        code, messages = self.invoke("run", "--lang", "en", "--job-root", self.job_root,
                                     "--output", self.output, "--mode", "visual", "--mode", "speech")
        self.assertEqual(code, 0, messages)
        predictions = self.output / "predictions.jsonl"
        records = [json.loads(line) for line in predictions.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(records[2]["moments"][0]["video_id"], "en_01")
        self.assertEqual(len(records[2]["candidates"]["visual"]), 1)
        (self.root / "en/videos/en_01.mp4").unlink()
        self.assertEqual(self.invoke("score", "--predictions", predictions, "--output", self.replay)[0], 0)
        for name in ("summary.json", "report.md"):
            self.assertEqual((self.output / name).read_bytes(), (self.replay / name).read_bytes())
        self.labels.write_text(json.dumps([self.query], indent=2), encoding="utf-8")
        self.assertEqual(self.invoke("score", "--predictions", predictions, "--output", self.replay)[0], 1)

    def test_fallback_writes_diagnostics_but_never_publishes_scores(self):
        self.assertEqual(self.invoke("prepare", "--lang", "en", "--job-root", self.job_root)[0], 0)
        with patch.object(StubProduction, "warnings", ["Speech semantic search failed"]):
            self.assertEqual(self.invoke("run", "--lang", "en", "--job-root", self.job_root,
                                         "--output", self.output)[0], 1)
        self.assertIn('"status": "degraded"', (self.output / "predictions.jsonl").read_text(encoding="utf-8"))
        self.assertFalse((self.output / "summary.json").exists())
        self.assertEqual(self.invoke("score", "--predictions", self.output / "predictions.jsonl",
                                     "--output", self.replay)[0], 1)


class V1ReleaseTests(unittest.TestCase):
    def test_version_and_v1_cutter_fixes(self):
        import video_search
        from video_search.v1 import cut_span_v1, cut_visual_span_v1

        self.assertEqual(video_search.__version__, "1.0.0")
        steps = [
            {"start": 10.0, "end": 18.0, "score": 0.55, "is_core": False},
            {"start": 18.0, "end": 26.0, "score": 3.60, "is_core": True},
            {"start": 26.0, "end": 34.0, "score": -0.60, "is_core": False},
        ]
        self.assertEqual(cut_span_v1(steps, 22.0, "explain gradient descent step by step"), (10.0, 26.0))
        vsteps = [
            {"start": 40.0, "end": 44.0, "score": 0.65, "is_core": False},
            {"start": 44.0, "end": 48.0, "score": 3.20, "is_core": True},
        ]
        self.assertEqual(cut_visual_span_v1(vsteps, 44.0, 48.0, 46.0), (40.0, 48.0))

    def test_recorded_v1_baseline_verifies_offline(self):
        bench_dir = str(Path(__file__).resolve().parents[1] / "benchmark_results")
        sys.path.insert(0, bench_dir)
        try:
            import verify_baseline

            scores = verify_baseline.verify()
            self.assertEqual(scores["all"]["n"], 294)
            self.assertEqual(scores["all"]["clips"]["r1_iou05"], 165)
            self.assertEqual(scores["holdout"]["clips"]["r1_iou05"], 134)
        finally:
            sys.path.remove(bench_dir)
