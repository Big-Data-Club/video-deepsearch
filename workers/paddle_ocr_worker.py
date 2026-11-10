"""Isolated GPU worker: one model load, incremental JSONL output, no API."""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(Path(__file__).resolve().parents[1] / "models" / "paddlex"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--confidence", type=float, default=.5)
    args = parser.parse_args()
    import paddle
    from paddleocr import PaddleOCR
    if not paddle.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 1:
        raise RuntimeError("GPU OCR requested but CUDA is not available in the OCR environment.")
    paddle.set_device("gpu:0")
    local_options = {}
    models = Path(__file__).resolve().parents[1] / "models/ppocr"
    for key, directory in (("text_detection_model_dir", "det"), ("text_recognition_model_dir", "rec")):
        folder = models / directory
        if (folder / "download.complete.json").is_file():
            local_options[key] = str(folder)
    ocr = PaddleOCR(**local_options, text_detection_model_name="PP-OCRv6_small_det",
                    text_recognition_model_name="PP-OCRv6_small_rec", device="gpu:0",
                    use_doc_orientation_classify=False, use_doc_unwarping=False,
                    use_textline_orientation=False, text_recognition_batch_size=16)
    frames = [json.loads(line) for line in (args.root / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    started = time.perf_counter()
    count = 0
    with (args.root / "ocr.jsonl.tmp").open("w", encoding="utf-8") as handle:
        for number, frame in enumerate(frames, 1):
            result = next(iter(ocr.predict(str(args.root / frame["thumbnail_path"]))))
            good = [(text, float(score), box.tolist()) for text, score, box in
                    zip(result["rec_texts"], result["rec_scores"], result["rec_polys"])
                    if text.strip() and float(score) >= args.confidence]
            if good:
                row = {"chunk_id": count, "frame_id": frame["frame_id"], "start": frame["start"],
                       "end": frame["end"], "text": "\n".join(item[0] for item in good),
                       "confidence": sum(item[1] for item in good)/len(good),
                       "boxes": [item[2] for item in good], "thumbnail_path": frame["thumbnail_path"]}
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                count += 1
            if number % 25 == 0 or number == len(frames):
                print(f"GPU OCR: {number}/{len(frames)} screenshots", flush=True)
    (args.root / "ocr.jsonl.tmp").replace(args.root / "ocr.jsonl")
    metadata = {"device": paddle.device.get_device(), "gpu": paddle.device.cuda.get_device_name(),
                "paddle": paddle.__version__, "frames": len(frames), "records": count,
                "inference_seconds": time.perf_counter() - started}
    (args.root / "ocr-runtime.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
