# Chấm Video Deepsearch Benchmark

Tài liệu hướng dẫn chấm điểm bộ dữ liệu `video_deepsearch_benchmark` (16 video, 294 câu truy vấn Tiếng Việt & Tiếng Anh).

## 1. Chuẩn chính thức `v1.0.0` (Always-INT8)

Phiên bản chính thức **`v1.0.0`** ([`src/video_search/v1/`](../src/video_search/v1/)) dùng kiến trúc không OCR gồm **EmbeddingGemma-2 INT8 (`15×3` windows) + Kev-4B INT8 + Qwen3-VL-Reranker-2B INT8** (`56.1%` `R@1, tIoU ≥ 0.5` trên 294 câu; `86.7%` Exact Jump).

Để kiểm định lại toàn bộ 294 dự đoán `v1.0.0` đã lưu offline (không cần GPU hay tải video):

```powershell
python benchmark_results/verify_baseline.py
```

Xem chi tiết kết quả nội bộ, kết quả zero-shot trên `QVHighlights` / `MomentSeeker` và lịch sử các bản `v0.1.0-beta` → `v0.5.0-beta` tại [`benchmark.md`](../benchmark.md) và [`CHANGELOG.md`](../CHANGELOG.md).

---

## 2. Chạy runner kế thừa (`v0.1.0-beta` Parakeet + OCR CLI)

Runner CLI dưới đây giữ lại để tái lập các phép đo đối chứng `v0.1.0-beta` (ASR cục bộ `nvidia/parakeet-tdt-0.6b-v2` + `PP-OCRv6` + `SigLIP 2`):

```powershell
$python = '.\.venv\Scripts\python.exe'
$env:Path = "$(Join-Path (Get-Location) '.venv/Scripts');$env:Path"
& $python -X utf8 -m video_search.benchmark validate
& $python -X utf8 video_deepsearch_benchmark/scripts/download_videos.py --lang all --video-id vi_01 en_01
& $python -X utf8 -m video_search.benchmark prepare --video-id vi_01 --video-id en_01
& $python -X utf8 -m video_search.benchmark run --video-id vi_01 --video-id en_01 --output data/benchmark/pilot
& $python -X utf8 -m video_search.benchmark score --predictions data/benchmark/pilot/predictions.jsonl --output data/benchmark/pilot-replay
```

## 3. Ý nghĩa các chỉ số chấm

- **`R@1, tIoU ≥ 0.5`** (chỉ số chính): Tỷ lệ câu truy vấn có đoạn hạng 1 đạt giao-trên-hợp thời gian (`tIoU`) từ `0.5` trở lên so với nhãn `exact`.
- **`SeekHit@1/@8`**: Mốc bắt đầu đoạn nằm trong khoảng `allowed`.
- **`OccurrenceRecall@8`**: Tỷ lệ số lần xuất hiện khác nhau tìm được trên các truy vấn nhiều phân đoạn.
- **`MTGS@8`**: Độ phủ thời lượng hợp các đoạn top 8 trên hợp các khoảng chuẩn.
