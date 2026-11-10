import importlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch


class FrameManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)
        self.capture = Mock()
        self.capture.isOpened.return_value = True
        self.capture.get.return_value = 2.0
        self.capture.read.side_effect = [(True, 0), (True, 0), (True, 10), (False, None)]

        self.cv2 = ModuleType("cv2")
        self.cv2.CAP_PROP_FPS = 5
        self.cv2.CAP_PROP_POS_FRAMES = 1
        self.cv2.COLOR_BGR2GRAY = 6
        self.cv2.VideoCapture = Mock(return_value=self.capture)
        self.cv2.cvtColor = lambda frame, _: frame

        def write_frame(path, frame):
            Path(path).write_bytes(b"test frame")
            return True

        self.cv2.imwrite = Mock(side_effect=write_frame)
        spec = importlib.util.spec_from_file_location(
            "frames_under_test",
            Path(__file__).resolve().parents[1] / "src/video_search/ocr/frames.py",
        )
        self.frames = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"cv2": self.cv2, "numpy": ModuleType("numpy")}):
            spec.loader.exec_module(self.frames)
        self.frames.calculate_mse = lambda left, right: (left - right) ** 2
        self.quiet = patch("sys.stdout", new_callable=io.StringIO)
        self.quiet.start()
        self.addCleanup(self.quiet.stop)

    def extract(self, **kwargs):
        return self.frames.extract_frames(
            "lecture.mp4", str(self.output), sample_rate=0.5, mse_threshold=10, **kwargs
        )

    def read_manifest(self):
        return json.loads(
            (self.output / "lecture/scene_frames_manifest.json").read_text(encoding="utf-8")
        )

    def test_default_return_still_contains_paths_and_manifest_only_kept_frames(self):
        paths = self.extract()
        records = self.read_manifest()
        self.assertEqual(len(paths), 2)
        self.assertTrue(all(isinstance(path, str) for path in paths))
        self.assertEqual([record["timestamp"] for record in records], [0.0, 1.0])
        self.assertEqual([record["frame_path"] for record in records], [str(Path(p).resolve()) for p in paths])
        self.assertTrue(all(Path(record["frame_path"]).is_file() for record in records))
        self.capture.release.assert_called_once()

    def test_records_return_matches_saved_manifest(self):
        records = self.extract(return_records=True)
        self.assertEqual(records, self.read_manifest())

    def test_timestamp_uses_original_fractional_fps(self):
        self.capture.get.return_value = 29.97
        self.capture.read.side_effect = [(True, 0), (True, 10), (False, None)]
        records = self.frames.extract_frames(
            "lecture.mp4", str(self.output), sample_rate=1, mse_threshold=10, return_records=True
        )
        self.assertAlmostEqual(records[1]["timestamp"], 30 / 29.97)
        self.assertNotEqual(records[1]["timestamp"], 1.0)

    def test_failed_image_write_does_not_publish_manifest(self):
        self.cv2.imwrite.side_effect = None
        self.cv2.imwrite.return_value = False
        with self.assertRaises(OSError):
            self.extract()
        self.capture.release.assert_called_once()
        self.assertFalse((self.output / "lecture/scene_frames_manifest.json").exists())

    def load_api(self):
        openai = ModuleType("openai")
        openai.OpenAI = Mock()
        with patch.dict(sys.modules, {"openai": openai}):
            return importlib.import_module("video_search.ocr.api_vlm")

    def run_api(self, source_args):
        api = self.load_api()
        from video_search.schemas import SceneCapture

        def process(client, frames, *args):
            self.assertEqual(frames[0].timestamp, 0.5)
            return [SceneCapture(frames[0].timestamp, frames[0].frame_path, "OCR text")]

        with patch.object(sys, "argv", ["ocr-api", *source_args, "--output-dir", str(self.output / "ocr")]), \
                patch.object(api, "get_client", return_value=object()), \
                patch.object(api, "process_frames_parallel", side_effect=process):
            api.main()
        result = json.loads((self.output / "ocr/scene_ocr_raw.json").read_text(encoding="utf-8"))
        self.assertEqual(result[0]["timestamp"], 0.5)
        self.assertEqual(result[0]["text"], "OCR text")

    def test_video_input_passes_extracted_records_directly_to_api(self):
        records = [{"timestamp": 0.5, "frame_path": "frame.jpg"}]
        config = {
            "paths": {"temp_frames": str(self.output)},
            "extractor": {"frame_interval_seconds": 5, "mse_threshold": 500},
        }
        with patch.dict(sys.modules, {"video_search.ocr.frames": self.frames}), \
                patch.object(self.frames, "extract_frames", return_value=records) as extract, \
                patch("video_search.config.load_config", return_value=config):
            self.run_api(["--video", "lecture.mp4"])
        extract.assert_called_once_with(
            video_path="lecture.mp4", output_dir=str(self.output),
            sample_rate=5, mse_threshold=500, return_records=True,
        )

    def test_existing_manifest_input_still_works(self):
        manifest = self.output / "existing.json"
        manifest.write_text(json.dumps([{"timestamp": 0.5, "frame_path": "frame.jpg"}]), encoding="utf-8")
        self.run_api(["--manifest", str(manifest)])


if __name__ == "__main__":
    unittest.main()
