import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video_search.segmentation.sliding_segments import chunk_segments
from video_search.ocr.filters import filter_records, expand_occurrences
from video_search.settings import load_settings, PROJECT_ROOT

class MergeTests(unittest.TestCase):
    def test_chunk_overlap_and_final_partial(self):
        segments = [{"start": i, "end": i+1, "text": str(i)} for i in range(35)]
        chunks = chunk_segments(segments)
        self.assertEqual([(r["start"], r["end"]) for r in chunks], [(0,20),(10,30),(20,35)])
        self.assertEqual(chunks[-1]["text"].split(), list(map(str, range(20,35))))
        with self.assertRaises(ValueError):
            chunk_segments(segments, size=10, overlap=10)

    def test_confidence_missing_on_vlm_is_retained(self):
        rows = [{"text": " hello ", "confidence": None, "frame_id": "f1", "start": 2,
                 "end": 2, "thumbnail_path": "f1.jpg"},
                {"text": "bad", "confidence": .2, "frame_id": "f2", "start": 3,
                 "end": 3, "thumbnail_path": "f2.jpg"}]
        result = filter_records(rows, {"min_confidence": .5})
        self.assertEqual([r["text"] for r in result], ["hello"])
        self.assertIsNone(result[0]["confidence"])
        self.assertEqual(rows[0]["text"], " hello ")

    def test_dedup_preserves_repeated_slide_timestamps(self):
        fake = ModuleType("Levenshtein")
        fake.ratio = lambda a,b: 1.0 if a == b else 0
        rows = [{"text": "same slide", "confidence": None, "frame_id": str(i),
                 "start": i, "end": i, "thumbnail_path": f"{i}.jpg"} for i in (2,100)]
        with patch.dict(sys.modules, {"Levenshtein": fake}):
            result = filter_records(rows, {"dedup_enabled": True})
        self.assertEqual(len(result), 1)
        expanded = expand_occurrences(result)
        self.assertEqual([r["start"] for r in expanded], [2,100])
        self.assertEqual([r["thumbnail_path"] for r in expanded], ["2.jpg","100.jpg"])

    def test_frame_dispatch(self):
        from video_search.frames import extract_frames
        from types import SimpleNamespace
        for backend, module in (("opencv_mse", "opencv_mse"), ("ffmpeg_ssim", "ffmpeg_ssim")):
            with patch(f"video_search.frames.{module}.extract_frames", return_value=[backend]) as run:
                cfg = SimpleNamespace(frame_backend=backend)
                self.assertEqual(extract_frames("v", "out", cfg), [backend])
                run.assert_called_once_with("v", "out", cfg)

    def test_config_independent_of_cwd(self):
        current = Path.cwd()
        try:
            os.chdir(PROJECT_ROOT.parent)
            self.assertEqual(load_settings()["embedding"]["backend"], "qwen3")
        finally:
            os.chdir(current)

    def test_manifest_invalidates_changed_frame_ocr_and_vector_backend(self):
        import importlib.util
        module_path = PROJECT_ROOT / "src/video_search/embeddings/visual_search.py"
        fake_np, fake_store = ModuleType("numpy"), ModuleType("video_search.retrieval.vector_store")
        fake_store.backend = lambda: "faiss"
        fake_store.build_index = lambda _: None
        fake_store.save_index = lambda *_: None
        fake_store.load_index = lambda *_: None
        with patch.dict(sys.modules, {"numpy": fake_np,
                "video_search.retrieval.vector_store": fake_store}):
            spec = importlib.util.spec_from_file_location("manifest_test_module", module_path)
            mod = importlib.util.module_from_spec(spec)
            with patch.dict(sys.modules, {spec.name: mod}):
                spec.loader.exec_module(mod)
                from dataclasses import replace
                with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / "tests") as tmp:
                    source = Path(tmp) / "video.mp4"
                    source.write_bytes(b"source identity")
                    cfg = mod.VisualConfig()
                    expected = mod.expected_manifest(source, cfg)
                    path = Path(tmp) / "manifest.json"
                    path.write_text(json.dumps({**expected, "complete": True}), encoding="utf-8")
                    self.assertTrue(mod.manifest_compatible(path, expected))
                    self.assertFalse(mod.manifest_compatible(path, mod.expected_manifest(
                        source, replace(cfg, frame_backend="opencv_mse"))))
                    self.assertFalse(mod.manifest_compatible(path, mod.expected_manifest(
                        source, replace(cfg, ocr_backend="paddleocr_vl", ocr_enabled=False))))
                    with patch.object(mod, "vector_backend", return_value="chroma"):
                        self.assertFalse(mod.manifest_compatible(path, mod.expected_manifest(source, cfg)))
                    source.write_bytes(b"changed source")
                    self.assertFalse(mod.manifest_compatible(path, mod.expected_manifest(source, cfg)))

    def test_local_model_only_used_when_download_complete_and_revision_matches(self):
        from video_search.embeddings import assets
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / "tests") as tmp:
            root = Path(tmp)
            folder = root / "models/siglip2"
            folder.mkdir(parents=True)
            repo = "google/siglip2-base-patch16-224"
            with patch.object(assets, "PROJECT_ROOT", root):
                self.assertEqual(assets.model_source(repo, "wanted"), repo)
                (folder / "download.complete.json").write_text(json.dumps({"revision": "wanted"}), encoding="utf-8")
                self.assertEqual(assets.model_source(repo, "wanted"), str(folder))
                self.assertEqual(assets.model_source(repo, "other"), repo)

    def test_source_files_have_valid_syntax(self):
        import ast
        for path in (PROJECT_ROOT / "src").rglob("*.py"):
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        ast.parse((PROJECT_ROOT / "app.py").read_text(encoding="utf-8"))

@unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy not installed")
class VectorBackendTests(unittest.TestCase):
    def test_roundtrip_and_backend_mismatch(self):
        import numpy as np
        from video_search.retrieval import vector_store as store
        for backend, dependency in (("faiss", "faiss"), ("chroma", "chromadb")):
            if not importlib.util.find_spec(dependency):
                continue
            with self.subTest(backend=backend), tempfile.TemporaryDirectory(dir=PROJECT_ROOT / "tests") as tmp:
                with patch.object(store, "backend", return_value=backend):
                    index = store.build_index([[1,0],[0,1],[-1,0]])
                    path = Path(tmp) / "index.faiss"
                    store.save_index(index, path)
                    loaded = store.load_index(path)
                    scores, positions = loaded.search(np.array([[1,0]], dtype="float32"), 2)
                    self.assertEqual(positions[0][0], 0)
                    self.assertAlmostEqual(float(scores[0][0]), 1, places=5)
                    self.assertEqual(loaded.ntotal, 3)
                with patch.object(store, "backend", return_value="chroma" if backend == "faiss" else "faiss"):
                    with self.assertRaises(ValueError):
                        store.load_index(path)

if __name__ == "__main__":
    unittest.main()
