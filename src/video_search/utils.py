import os
import time
from datetime import datetime

# ==========================================
# PHẦN 1: TIMER & BÁO CÁO (Gộp từ timer.py)
# ==========================================
# Đường dẫn file báo cáo nằm ở thư mục gốc project (video2text_project/Chat/report.md)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORT_FILE = os.path.join(PROJECT_ROOT, "Chat", "report.md")

def create_report_if_not_exists():
    """Tự động tạo file nếu chưa có"""
    if not os.path.exists(REPORT_FILE):
        os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)
        with open(REPORT_FILE, "w", encoding="utf-8") as f:
            f.write("# BÁO CÁO THỜI GIAN CHẠY DỰ ÁN\n\n")

def start_timer():
    """Bắt đầu đo thời gian"""
    return time.time()

def stop_timer(start_time):
    """Kết thúc đo thời gian, trả về số giây"""
    return time.time() - start_time

def format_time(seconds):
    """Định dạng thời gian (VD: 1 phút 20 giây)"""
    if seconds < 60:
        return f"{seconds:.2f} giây"
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes} phút {secs:.2f} giây"

def generate_report(video_path, num_frames, extract_time, ocr_time, total_ocr_frames, filter_time=None, total_time=None):
    """Hàm duy nhất để tính toán và ghi báo cáo (KHÔNG XÓA dữ liệu cũ)"""
    create_report_if_not_exists()
    
    video_name = os.path.basename(video_path)
    last_frame_name = total_ocr_frames[-1]['filename'] if total_ocr_frames else "N/A"
    video_duration = last_frame_name.split('_')[-1].replace('.jpg', '') if total_ocr_frames else "N/A"
    avg_time_per_frame = ocr_time / num_frames if num_frames > 0 else 0
    
    with open(REPORT_FILE, "a", encoding="utf-8") as f:
        f.write(f"\n{'='*50}\n")
        f.write(f"## Video: {video_name}\n")
        f.write(f"**Thời gian chạy:** {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}\n\n")
        f.write(f"- **Thời lượng video:** {video_duration}\n")
        f.write(f"- **Tổng số frame thu được:** {num_frames}\n")
        f.write(f"- **Thời gian trích xuất frame (Extract):** {format_time(extract_time)}\n")
        f.write(f"- **Thời gian nhận diện văn bản (OCR):** {format_time(ocr_time)}\n")
        f.write(f"- **Thời gian OCR trung bình mỗi frame:** {format_time(avg_time_per_frame)}\n")
        if filter_time is not None:
            f.write(f"- **Thời gian lọc trùng lặp:** {format_time(filter_time)}\n")
        if total_time is not None:
            f.write(f"- **Tổng thời gian chạy toàn bộ quá trình:** {format_time(total_time)}\n\n")
    
    print(f"Báo cáo đã được ghi vào: {REPORT_FILE}")

def print_summary(extract_time, ocr_time, filter_time, total_time, final_frame_count):
    """In ra terminal toàn bộ thông tin tổng kết"""
    print(f"\n   TỔNG KẾT TOÀN BỘ QUÁ TRÌNH:")
    print(f"Tổng thời gian chạy: {format_time(total_time)}")
    print(f"Thời gian trích xuất: {format_time(extract_time)}")
    print(f"Thời gian OCR: {format_time(ocr_time)}")
    print(f"Thời gian lọc trùng: {format_time(filter_time)}")
    print(f"Số frame cuối cùng sau khi lọc: {final_frame_count}")

# ==========================================
# PHẦN 2: HÀM TIỆN ÍCH XỬ LÝ DỮ LIỆU
# ==========================================
def parse_md_to_ocr_results(md_file_path):
    """
    Đọc file .md (kết quả OCR) và chuyển thành danh sách ocr_results.
    """
    if not os.path.exists(md_file_path):
        return []
    
    ocr_results = []
    current_data = {}
    
    with open(md_file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    
    for line in lines:
        line_str = line.strip()
        # Accept headers written by earlier versions as well.
        line_str = line_str.replace("\U0001f4c2 ", "").replace("\U0001f552 ", "")
        
        # Bắt đầu 1 block frame mới từ tiêu đề "## File ảnh:" hoặc "## Thời điểm:"
        if line_str.startswith("## File ảnh:") or line_str.startswith("## Thời điểm:"):
            if current_data and 'filename' in current_data:
                ocr_results.append(current_data)
            
            current_data = {'text': '', 'filename': ''}
            filename = line_str.split(":")[-1].strip()
            # Nếu chỉ có time_str thì tự tạo filename dạng frame_...
            if not filename.endswith('.jpg'):
                filename = f"frame_{filename}.jpg" if not filename.startswith('frame_') else f"{filename}.jpg"
            current_data['filename'] = filename

        elif line_str.startswith("**Nội dung:**"):
            continue
            
        elif 'text' in current_data and line_str and not line_str.startswith("---"):
            current_data['text'] += line_str + "\n"
    
    # Append block cuối cùng
    if current_data and 'filename' in current_data:
        ocr_results.append(current_data)
        
    for data in ocr_results:
        data['text'] = data['text'].strip()
        if 'frame_path' not in data:
            data['frame_path'] = ""
            
    return ocr_results

def find_video_in_folder(folder_path, video_name=None, direct_path=None):
    """Tự động tìm video"""
    # 1. Nếu direct_path là file thực tế tồn tại thì dùng
    if direct_path and os.path.exists(direct_path):
        return direct_path
    if direct_path and os.path.exists(os.path.join(folder_path, direct_path)):
        return os.path.join(folder_path, direct_path)

    # 2. Nếu tìm theo tên file cụ thể
    if video_name and not video_name.startswith("http"):
        video_path = os.path.join(folder_path, video_name)
        if os.path.exists(video_path):
            return video_path
        if not video_name.endswith('.mp4'):
            video_path = os.path.join(folder_path, video_name + '.mp4')
            if os.path.exists(video_path):
                return video_path

    # KHÔNG lấy file mặc định nữa để tránh ăn nhầm file rác/hỏng
    return None


