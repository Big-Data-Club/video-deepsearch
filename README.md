# Video Deepsearch

Video Deepsearch giúp tìm đoạn video theo câu hỏi bằng ngôn ngữ tự nhiên. Ứng dụng trích chữ trong khung hình bằng OCR, chuyển lời nói thành văn bản bằng ASR, rồi kết hợp nội dung theo mốc thời gian để lập chỉ mục và trả về các đoạn liên quan.

## Cài đặt trên Windows

Cài Git, Python 3.12 và [uv](https://docs.astral.sh/uv/getting-started/installation/). Clone repository rồi mở PowerShell trong thư mục dự án:

```powershell
if (!(Test-Path .\.venv\Scripts\python.exe)) { uv venv --python 3.12 .venv }
uv pip install --python .\.venv\Scripts\python.exe -e ".[production]" huggingface-hub
if (!(Test-Path .env)) { Copy-Item configs/.env.production.example .env }
```

Điền khóa API và cấu hình dịch vụ trong `.env` nếu dùng dịch vụ bên ngoài.

### Tải model

Các file model không lưu trong Git; tải riêng từ Hugging Face sau khi clone:

```powershell
.\.venv\Scripts\python.exe scripts/download_models.py
```

Nếu tải bị gián đoạn, chạy lại `download_models.py`. Script báo lỗi và trả mã khác 0 nếu có model tải thất bại. Phiên bản và checksum các model chính nằm trong `models/MODEL_MANIFEST.txt`.

Để dùng PaddleOCR GPU và Parakeet trên Windows, cần GPU NVIDIA và driver tương thích với các bản CUDA được script cài:

```powershell
.\scripts\setup_gpu_ocr.ps1
.\scripts\setup_parakeet.ps1
```

Các môi trường này tải thêm thư viện lớn. OCR Paddle trên WSL dùng `scripts/setup_gpu_ocr.sh`. Một số backend cần hệ thống hoặc dịch vụ riêng; tải xong model chưa xác nhận GPU hay mọi backend hoạt động trên từng máy.

### Chạy ứng dụng

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Trước khi đẩy lên Git, kiểm tra danh sách bằng `git status --short` và `git check-ignore models/<ten-file-model>`. Không đưa khóa API vào Git; dùng `.env` cục bộ.


## Kết quả benchmark

Xem [chuẩn benchmark hiện tại và lịch sử thử nghiệm](benchmark.md): **EmbeddingGemma-2 (`15×3` windows) + Qwen3-VL-Reranker-2B** (kết hợp Kev-4B định tuyến lời nói/hình ảnh và cắt đoạn `[start, end]` bằng Qwen3-VL-Reranker-2B). Đây là chuẩn so sánh benchmark, không thay đổi backend mặc định của ứng dụng Streamlit. Dữ liệu kết quả nằm trong [`benchmark_results/`](benchmark_results/).
