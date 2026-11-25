# Chấm Video Deepsearch Benchmark

Bộ chấm truy vấn trong một video đã biết. ASR chạy cục bộ bằng `nvidia/parakeet-tdt-0.6b-v2`. Điểm VI mang tính thăm dò vì NVIDIA chỉ công bố hỗ trợ tiếng Anh. [Model card của NVIDIA](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)

## Chạy trên Windows

Mở PowerShell trong thư mục `video_deepsearch`. Dùng môi trường production và worker Parakeet, OCR đã cài theo hướng dẫn của dự án.

```powershell
$python = '.\.venv\Scripts\python.exe'
$env:Path = "$(Join-Path (Get-Location) '.venv/Scripts');$env:Path"
& $python -X utf8 -m video_search.benchmark validate
& $python -X utf8 video_deepsearch_benchmark/scripts/download_videos.py --lang all --video-id vi_01 en_01
& $python -X utf8 -m video_search.benchmark prepare --video-id vi_01 --video-id en_01
& $python -X utf8 -m video_search.benchmark run --video-id vi_01 --video-id en_01 --output data/benchmark/pilot
& $python -X utf8 -m video_search.benchmark score --predictions data/benchmark/pilot/predictions.jsonl --output data/benchmark/pilot-replay
```

Để chạy toàn bộ, tải MP4 với `--lang all` và bỏ các bộ lọc `--video-id`. `run` cần một thư mục đầu ra mới cho mỗi lần chạy. Dùng `--lang vi` hoặc `--lang en` để chọn một tập. `--dataset` trỏ đến thư mục chứa hai tập JSON và MP4. `--job-root` đổi vị trí cache khi chạy `prepare` hoặc `run`. Mỗi job được định danh theo video và SHA-256 của MP4.

Mặc định `run` dùng `combined`. Có thể lặp `--mode` để chạy `combined`, `text` (ASR + OCR), `speech` (ASR), `ocr` hoặc `visual` trên cùng dữ liệu. Cấu hình OCR, lấy frame, embedding và reranking dùng cấu hình production hiện thời. Sau khi đổi cấu hình đánh chỉ mục, chạy lại `prepare`.

## Đọc kết quả

- `report.md` hiển thị điểm theo ngôn ngữ, kiểu truy vấn, độ khó, trạng thái nhãn và tổ hợp modality. `summary.json` có cỡ mẫu, toàn bộ ngưỡng tIoU, kết quả theo cặp diễn đạt và chỉ số từng truy vấn.
- `predictions.jsonl` lưu thứ hạng cuối, bằng chứng trước và sau hợp nhất, thời gian tìm kiếm và nguồn chỉ mục. `score` kiểm tra dấu vân tay JSON và tái chấm offline với cùng nhãn. Có thể giới hạn báo cáo đã chấm theo `--lang` và `--video-id`.
- Điểm chính là **R@1 tại tIoU ≥ 0,5** trên nhãn chính xác. `SeekHit@1/@8` đo mốc bắt đầu nằm trong vùng cho phép, kể cả kết quả là một frame. `OccurrenceRecall@8` đo số lần xuất hiện khác nhau tìm được trên truy vấn nhiều đoạn. `MTGS@8` so thời lượng hợp các đoạn top 8 với hợp các khoảng chuẩn.
- Truy vấn rỗng kết quả vẫn có điểm 0. Lần chạy gặp lỗi hoặc chuyển sang khớp từ khóa giữ lại chẩn đoán trong JSONL và thoát mã khác 0. Sau khi sửa lỗi, chạy lại vào thư mục đầu ra mới.


## Chuẩn so sánh các thử nghiệm seek & clip-cutting

Các lệnh trên chạy pipeline production. Chuẩn thử nghiệm hiện tại dùng **EmbeddingGemma-2 (`15×3` windows) + Qwen3-VL-Reranker-2B** (với Kev-4B chọn từ nói và Qwen3-VL-Reranker-2B chọn khung hình kiêm cắt biên `[start, end]`); chấm lại cả mốc nhảy đầu tiên và độ khớp đoạn (`tIoU`) đã lưu bằng `python benchmark_results/verify_baseline.py` từ thư mục gốc. Xem [kết quả và cách chấm](../benchmark.md), tách biệt với runner production.
