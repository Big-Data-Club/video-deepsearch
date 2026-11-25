# Video Deepsearch Benchmark (EN & VI)

Bộ dữ liệu đánh giá (benchmark) hoàn chỉnh cho hệ thống **Video Deepsearch đa phương thức** (Lời nói / ASR, Chữ trên màn hình / OCR, và Hình ảnh / Visual), được tách riêng thành 2 tập **Tiếng Việt (`vi`)** và **Tiếng Anh (`en`)** để đo đạc độc lập.

---

## 1. Thống kê tổng quan bộ dữ liệu

| Chỉ tiêu | Tập Tiếng Việt (`vi/`) | Tập Tiếng Anh (`en/`) | Tổng cộng |
| :--- | :---: | :---: | :---: |
| **Số video (720p MP4)** | 8 video (`02:19:57`) | 8 video (`01:49:22`) | **16 video (`04:09:19`)** |
| **Tổng số câu truy vấn** | **167 câu** (14–27 câu/video) | **127 câu** (15–18 câu/video) | **294 câu** |
| **Tổng số mốc thời gian chuẩn (`all_intervals`)** | **216 mốc** | **148 mốc** | **364 mốc** |
| **Kiểu truy vấn (`query_style`)** | Đủ 5 kiểu (`short_keyword`, `keyword`, `question`, `visual_desc`, `paraphrase`) | Đủ 5 kiểu (`short_keyword`, `keyword`, `question`, `visual_desc`, `paraphrase`) | Từ 1–2 từ tới câu phức tạp |
| **Độ khó câu hỏi (`difficulty`)** | Đủ 3 mức (`easy`, `medium`, `hard`) | Đủ 3 mức (`easy`, `medium`, `hard`) | Đủ 3 mức độ khó |
| **Cặp kiểm tra chéo (`variant_group`)** | **15 cặp** (30 câu) | **16 cặp** (32 câu) | **31 cặp** (62 câu) |

### Đa dạng loại hình video (16/16 video dưới 26 phút)
* **Tập Việt (8 video):** Slide đánh máy sạch (`slide_clean`, `slide_lecturer`), Slide kết hợp viết tay & highlight (`slide_handwritten`), Giảng viên đứng trước bảng phấn xanh (`chalkboard_lecturer`), và Animation/đồ họa minh họa (`animation_diagram`).
* **Tập Anh (8 video):** Slide MIT/CS50 đánh máy siêu nét (`slide_clean`, `slide_lecturer`), Bảng trắng viết tay & giọng Ấn Độ (`whiteboard_lecturer`), Bảng đen điện tử viết tay neon (`handwritten_dark`), Giảng viên/MC nói trực tiếp (`lecturer_talk`), và Animation 3Blue1Brown (`animation_diagram`).

---

## 2. Cấu trúc thư mục

```text
video_deepsearch_benchmark/
├── README.md                  # Tài liệu mô tả bộ benchmark
├── benchmark_input.xlsx       # File Excel tổng hợp 4 tab (videos_vi, queries_vi, videos_en, queries_en)
├── vi/
│   ├── videos_vi.json         # Metadata 8 video tiếng Việt
│   ├── queries_vi.json        # 167 câu hỏi + 216 mốc thời gian chuẩn (tiếng Việt)
│   ├── videos/                # Chứa 8 file vi_01.mp4 ... vi_08.mp4
│   └── subtitles/             # Phụ đề .vtt gốc/tự động tải kèm (để tham khảo)
├── en/
│   ├── videos_en.json         # Metadata 8 video tiếng Anh
│   ├── queries_en.json        # 127 câu hỏi + 148 mốc thời gian chuẩn (tiếng Anh)
│   ├── videos/                # Chứa 8 file en_01.mp4 ... en_08.mp4
│   └── subtitles/             # Phụ đề .vtt gốc/tự động tải kèm (để tham khảo)
└── scripts/
    ├── excel_to_json.py       # Chuyển benchmark_input.xlsx -> JSON + kiểm định lỗi
    └── download_videos.py     # Tải hàng loạt video 720p (.mp4) bằng yt-dlp
```

---

## 3. Cấu trúc chuẩn của file `queries_{vi,en}.json`

Mỗi phần tử hỗ trợ đầy đủ cả **1 mốc** lẫn **nhiều mốc thời gian** (khi 1 từ khóa ngắn xuất hiện ở nhiều chỗ trong video):

```json
{
  "query_id": "vi_q024",
  "video_id": "vi_01",
  "query": "số phức liên hợp",
  "query_lang": "vi",
  "query_style": "short_keyword",
  "target_modality": ["speech", "ocr"],
  "difficulty": "easy",
  "variant_group": null,
  "exact_interval": { "start_sec": 285, "end_sec": 338, "start_str": "04:45", "end_str": "05:38" },
  "allowed_interval": { "start_sec": 273, "end_sec": 350, "start_str": "04:33", "end_str": "05:50" },
  "all_intervals": [
    {
      "exact": { "start_sec": 285, "end_sec": 338, "start_str": "04:45", "end_str": "05:38" },
      "allowed": { "start_sec": 273, "end_sec": 350, "start_str": "04:33", "end_str": "05:50" }
    },
    {
      "exact": { "start_sec": 375, "end_sec": 387, "start_str": "06:15", "end_str": "06:27" },
      "allowed": { "start_sec": 363, "end_sec": 399, "start_str": "06:03", "end_str": "06:39" }
    }
  ],
  "num_occurrences": 6,
  "evidence": "Từ khóa ngắn xuất hiện tại 6 đoạn (...)",
  "status": "ai_annotated"
}
```

### Ý nghĩa các trường thiết kế
1. **`exact_interval`, `allowed_interval` & `all_intervals` (Khớp chunk 15s + hỗ trợ đa vị trí):**
   * `all_intervals`: Danh sách **tất cả** các khoảng thời gian nội dung đó xuất hiện trong video (mỗi khoảng gồm cả `exact` và `allowed` đã đệm biên phù hợp chunk 15s).
   * `num_occurrences`: Số đoạn xuất hiện (`>= 1`).
   * `exact_interval` / `allowed_interval`: Lưu khoảng xuất hiện đầu tiên để tương thích ngược với code chấm đơn giản.
   * Trong Excel (`benchmark_input.xlsx`), các mốc của câu xuất hiện nhiều lần được phân tách bằng dấu chấm phẩy `; ` (vd: `04:45; 06:15; 09:48`).
2. **`query_style` (5 kiểu truy vấn thực tế):**
   * `short_keyword`: Từ khóa siêu ngắn **1–2 từ/thuật ngữ** (vd: `"môđun"`, `"Casio"`, `"2NF"`, `"thrashing"`, `"dirty bit"`, `"IBM"`), liệt kê đủ tất cả các đoạn xuất hiện.
   * `keyword`: Cụm từ khóa ngắn 4–10 từ.
   * `question`: Câu hỏi tự nhiên đầy đủ.
   * `paraphrase`: Diễn đạt đồng nghĩa, **tránh dùng từ khóa gốc** trong video (test sức mạnh Dense Embedding).
   * `visual_desc`: Mô tả thuần hình ảnh/màu sắc/hình khối, không chép nguyên văn chữ slide (ép nhánh Visual / SigLIP 2 tự hoạt động).
3. **`variant_group` (31 cặp kiểm tra độ ổn định — Query Robustness):**
   * 2 câu cùng mã `variant_group` (vd `vi_01_g1`) là 2 cách gõ khác kiểu nhau cùng trỏ về 1 mốc thời gian.

---

## 4. Cách cập nhật / tải lại video

* **Chỉnh sửa trực tiếp trên `benchmark_input.xlsx` rồi xuất lại JSON:**
  ```bash
  python3 scripts/excel_to_json.py
  ```
* **Tải lại video 720p (nếu máy khác chưa có thư mục `videos/`):**
  ```bash
  python3 scripts/download_videos.py --lang all
  ```


## Kết quả và phân tập so sánh

Xem [lịch sử và baseline hiện tại](../benchmark.md). Bảng so sánh dùng 252 câu trên 14 video (bỏ `en_02` và `vi_02` đã dùng cho pilot); tập đầy đủ vẫn có 294 câu và 16 video. Kết quả seek đo mốc nhảy đầu tiên trong một khoảng được gán nhãn, không đòi trùng đúng một giây cụ thể.
