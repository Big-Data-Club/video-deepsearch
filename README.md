# Video Deepsearch v1.0

**Video Deepsearch v1.0** là hệ thống tìm kiếm và cắt đoạn video đa phương thức theo ngôn ngữ tự nhiên (Tiếng Việt & Tiếng Anh), vận hành hoàn toàn ở chế độ **Always-INT8** (`~7.90 GB` VRAM cho cả 3 model nạp đồng thời trên GPU, không cần OCR):

1. **`EmbeddingGemma-2` INT8 (`15×3` windows, `725.6 MB`):** Nhúng đồng nhất lời nói (Whisper word timestamps), ảnh chụp khung hình gốc và cửa sổ đa khung hình.
2. **`Kev-4B` INT8 (`4,626.2 MB`, gộp sẵn 248 lớp LoRA):** Định tuyến mềm lời nói/hình ảnh (`speech` vs. `screen`) và nhảy chính xác tới từng từ trả lời (`jump_seconds`).
3. **`Qwen3-VL-Reranker-2B` INT8 (`2,716.2 MB`):** Xếp hạng lại dải chuyển động `2×2` (Stage 1) và cắt biên đoạn `[start, end]` theo ngữ cảnh đoạn văn / cảnh hình ảnh (Stage 2 Fixes #1–#3).

Lịch sử các bản thử nghiệm trước (`v0.1.0-beta` → `v0.5.0-beta`) được ghi đầy đủ trong [`CHANGELOG.md`](CHANGELOG.md).

---

[Hướng dẫn chấm benchmark VI/EN bằng CLI](evaluation/README.md)

## Cài đặt trên Windows

Cài Git, Python 3.12 và [uv](https://docs.astral.sh/uv/getting-started/installation/). Clone repository rồi mở PowerShell trong thư mục dự án:

```powershell
if (!(Test-Path .\.venv\Scripts\python.exe)) { uv venv --python 3.12 .venv }
uv pip install --python .\.venv\Scripts\python.exe -e ".[production,int8]" huggingface-hub
if (!(Test-Path .env)) { Copy-Item configs/.env.production.example .env }
```

### API bên ngoài và API key

Với giao diện Streamlit hiện tại, chỉ cần **Groq API key**. Tạo key tại [Groq Console](https://console.groq.com/keys), rồi điền vào `.env` ở thư mục gốc:

```dotenv
GROQ_API_KEY=gsk_...
```

Key này được dùng ở các bước sau:

- **Transcribe bằng Groq Whisper** (`whisper-large-v3`): gửi audio của video lên Groq khi chưa có transcript lưu sẵn. Có thể chọn thay thế bằng YouTube subtitles hoặc Parakeet chạy local để không gọi Groq ở bước này.
- **Generate summary**: gửi transcript lên Groq khi bấm nút tạo/tạo lại summary.
- **Trả lời câu hỏi trong Complete search**: gửi phần transcript liên quan lên Groq khi yêu cầu tạo câu trả lời.

Vì vậy, YouTube subtitles, Parakeet, tìm kiếm/embedding local và OCR local không cần API key. Tải video/subtitles từ YouTube và tải model public từ Hugging Face cần kết nối Internet nhưng không cần key. Các lệnh OCR API legacy (`video_search.cli ocr-api`) dùng riêng `OPENAI_API_KEY` và `OPENAI_BASE_URL`; không cần cấu hình chúng để chạy giao diện Streamlit hiện tại.

`.env` đã được Git bỏ qua; không chia sẻ file này hoặc commit API key. Nội dung audio/transcript dùng trong các bước Groq kể trên sẽ được gửi tới dịch vụ Groq.

### Tải model & chuyển đổi sang INT8 (`v1.0`)

Các file trọng số không lưu trong Git (`models/*`). Tải các checkpoint gốc đã ghim revision từ Hugging Face và chuyển đổi một lần sang `models/int8/*` (`7.88 GB` tổng cộng):

```powershell
.\.venv\Scripts\python.exe scripts/download_models.py
.\.venv\Scripts\python.exe scripts/convert_models_int8.py
```

Phiên bản và đường dẫn các model nằm trong [`models/MODEL_MANIFEST.txt`](models/MODEL_MANIFEST.txt). Engine INT8 chính nằm tại [`src/video_search/v1/`](src/video_search/v1/) (`UnifiedInt8Stack`, tự động dùng nhân Fused Triton W8A8 Tensor Cores + Triton `fla` trên GPU `sm_80+` và tự động fallback trên GPU đời cũ/CPU).

*(Tùy chọn cho giao diện `v0.x-beta` cũ dùng OCR/Parakeet: chạy `python scripts/download_models.py --legacy`, `.\scripts\setup_gpu_ocr.ps1` và `.\scripts\setup_parakeet.ps1`.)*

### Chạy giao diện & kiểm tra nhanh

```powershell
# Kiểm định offline toàn bộ 294 dự đoán chuẩn v1.0.0 (không cần GPU/media)
.\.venv\Scripts\python.exe benchmark_results/verify_baseline.py

# Chạy giao diện Streamlit
.\.venv\Scripts\python.exe -m streamlit run app.py
```

---

## Kết quả Benchmark (`v1.0.0`)

Chi tiết phương pháp, bảng đối sánh 10 mã nguồn mở và lịch sử các bản beta nằm trong [`benchmark.md`](benchmark.md) và [`benchmark_results/`](benchmark_results/):

| Bộ đánh giá                             | Số câu |  `v0.1.0-beta` |   `v0.4.0-beta` |        **`v1.0.0`** | Chỉ số bổ sung (`v1.0.0`)                                           |
| ------------------------------------------- | -------: | ---------------: | ----------------: | --------------------------: | ------------------------------------------------------------------------ |
| **Internal All (16 video EN+VI)**     |      294 | `7.5%` R@1@0.5 | `45.2%` R@1@0.5 | **`56.1%` R@1@0.5** | `75.2%` R@1@0.3 · `70.1%` R@8@0.5 · **`86.7%` Exact Jump** |
| **Internal Holdout (14 video)**       |      252 |               — | `42.9%` R@1@0.5 | **`53.2%` R@1@0.5** | `72.6%` R@1@0.3 · `66.7%` R@8@0.5 · **`85.7%` Exact Jump** |
| **Hard Subset (các câu sai cũ)**   |      157 |               — |                — | **`21.0%` R@1@0.5** | `54.1%` R@1@0.3 (`33/157` câu khó được giải quyết)            |
| **QVHighlights-TimeLens (Zero-shot)** |       50 |               — |  `20.0%` R1@0.5 |  **`28.0%` R1@0.5** | Vượt zero-shot `Qwen2.5-VL-7B-Instruct` (`27.8%`)                  |
| **QVHighlights `val` (Zero-shot)**  |       50 |               — |  `32.0%` R1@0.5 |  **`36.0%` R1@0.5** | **`24.0%` R1@0.7** · `34.92` mIoU                             |
| **MomentSeeker `t2v` (Zero-shot)**  |       73 |               — |  `11.0%` R1@0.5 |  **`20.6%` R1@0.5** | **`28.8%` R1@0.3** · `20.75` mIoU                             |
