# Video Deepsearch

Groq API key: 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

Video Deepsearch giúp tìm đoạn video theo câu hỏi bằng ngôn ngữ tự nhiên. Ứng dụng trích chữ trong khung hình bằng OCR, chuyển lời nói thành văn bản bằng ASR, rồi kết hợp nội dung theo mốc thời gian để lập chỉ mục và trả về các đoạn liên quan.

## Chạy ứng dụng

Từ thư mục dự án trên Windows, dùng môi trường Python 3.12 đã tạo tại `.venv`. Nếu chưa có môi trường, tạo bằng `uv venv --python 3.12 .venv`. Cài thư viện và tạo cấu hình lần đầu:

```powershell
uv pip install --python .\.venv\Scripts\python.exe -e ".[production]"
if (!(Test-Path .env)) { Copy-Item configs/.env.production.example .env }
```

Điền khóa API vào `.env` nếu dùng dịch vụ bên ngoài. Mở giao diện Streamlit bằng lệnh:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Tải mã nguồn và model

Git chỉ lưu mã nguồn, cấu hình mẫu và danh sách model. Các model được tải riêng từ Hugging Face sau khi clone. 

Trên Windows, cài Git, Python 3.12 và [uv](https://docs.astral.sh/uv/getting-started/installation/), sau đó mở PowerShell tại thư mục chứa dự án:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[production]" huggingface-hub
.\.venv\Scripts\python.exe scripts/download_models.py
Copy-Item configs/.env.production.example .env
```

Thay URL và tên thư mục bằng thông tin repository. Nếu tải bị gián đoạn, chạy lại lệnh `download_models.py`. Script báo lỗi và trả mã khác 0 nếu có model tải không thành công. Danh sách phiên bản và checksum model chính nằm trong `models/MODEL_MANIFEST.txt`.

Để dùng PaddleOCR GPU và Parakeet trên Windows, cần GPU NVIDIA và driver tương thích với các bản CUDA được script cài. Chạy thêm:

```powershell
.\scripts\setup_gpu_ocr.ps1
.\scripts\setup_parakeet.ps1
```

Các môi trường này tải thêm thư viện có dung lượng lớn. OCR Paddle trên WSL có script `scripts/setup_gpu_ocr.sh`. Cấu hình khóa và dịch vụ trong `.env`, rồi chạy Streamlit theo lệnh ở trên. Một số backend có yêu cầu hệ thống hoặc dịch vụ riêng, việc tải model hoàn tất chưa xác nhận GPU và mọi backend hoạt động trên từng máy.

Trước khi đẩy lên Git, kiểm tra danh sách bằng `git status --short` và `git check-ignore models/<ten-file-model>`. README hiện chứa khóa API theo yêu cầu của chủ dự án, bất kỳ ai có quyền đọc repository đều có thể thấy khóa đó.
