import cv2
import math
import os
import numpy as np
import json
from pathlib import Path

def calculate_mse(imageA, imageB):
    """
    Tính toán Mean Squared Error (MSE) giữa 2 ảnh.
    Nguồn: Wang et al. (2004) - Image Quality Assessment.
    """
    # Chuyển ảnh về ma trận số thực (float) để tính toán không bị tràn bộ nhớ
    err = np.sum((imageA.astype("float") - imageB.astype("float")) ** 2)
    err /= float(imageA.shape[0] * imageA.shape[1])
    return err

def extract_frames(video_path, output_dir, sample_rate=1, mse_threshold=500, target_folder_name=None, *, return_records=False):
    """
    Cắt frame từ video và loại bỏ frame trùng lặp bằng MSE.
    Lưu manifest kèm ảnh. return_records=True trả các bản ghi timestamp/frame_path;
    mặc định trả danh sách đường dẫn như luồng OCR local đang dùng.
    """
    print(f"⏳ Đang mở video: {video_path}...")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("Lỗi: Không thể mở được video. Hãy kiểm tra lại đường dẫn!")
        return []

    # Lấy FPS và tính toán Frame Interval
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(video_fps) or video_fps <= 0 or sample_rate <= 0:
        cap.release()
        raise ValueError("FPS and frame interval must be positive")
    fps = max(1, round(video_fps)) # Lấy số khung hình/giây
    frame_interval = max(1, int(fps * sample_rate)) # bước nhảy khung hình
    print(f"ℹ FPS: {fps}")
    print(f"ℹ Frame Interval: {frame_interval}")

    # Lấy tên video (không có đuôi .mp4) để tạo tên folder
    video_filename = os.path.basename(video_path)
    video_name_no_ext = os.path.splitext(video_filename)[0]
    
    # Tạo đường dẫn folder con trong temp_frames
    target_dir = os.path.join(output_dir, video_name_no_ext)
    
    # Kiểm tra nếu folder đã tồn tại thì xóa toàn bộ file trong đó
    if os.path.exists(target_dir):
        print(f"Folder '{video_name_no_ext}' đã tồn tại. Đang xóa các file cũ...")
        for filename in os.listdir(target_dir):
            file_path = os.path.join(target_dir, filename)
            if os.path.isfile(file_path):
                os.remove(file_path)
    else:
        os.makedirs(target_dir) # Tạo folder mới nếu chưa tồn tại
    
    saved_frames = []
    frame_records = []
    prev_gray_frame = None
    count = 0
    saved_count = 0

    while True:
        # Nhảy đến frame cần lấy để tiết kiệm thời gian đọc
        cap.set(cv2.CAP_PROP_POS_FRAMES, count)
        ret, frame = cap.read()
        
        if not ret:
            break # Hết video
            
        # Chuyển ảnh sang thang độ xám (Grayscale) để so sánh MSE nhanh hơn
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        is_different = True
        if prev_gray_frame is not None:
            mse = calculate_mse(gray_frame, prev_gray_frame)
            if mse < mse_threshold:
                is_different = False # Ảnh giống ảnh trước đó
                
        if is_different:
            # Tính thời gian dựa trên frame hiện tại và FPS
            seconds = int(count / fps)
            minutes = int(seconds / 60)
            secs = seconds % 60
            time_str = f"{minutes:02d}m{secs:02d}s"

            # Đổi tên file: frame_sothutu_phut_giay.jpg
            frame_name = f"frame_{count:05d}_{time_str}.jpg"
            frame_path = os.path.join(target_dir, frame_name)
            if not cv2.imwrite(frame_path, frame):
                cap.release()
                raise OSError(f"Không ghi được frame: {frame_path}")
            
            saved_frames.append(frame_path)
            frame_records.append({
                "timestamp": count / video_fps,
                "frame_path": str(Path(frame_path).resolve()),
            })
            prev_gray_frame = gray_frame
            saved_count += 1
            print(f"Đã lưu: {frame_name} (MSE: {'N/A' if saved_count==1 else f'{mse:.2f}'})")

        count += frame_interval # Nhảy tới mốc thời gian tiếp theo

    cap.release()
    manifest_path = Path(target_dir) / "scene_frames_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(frame_records, f, indent=2, ensure_ascii=False)
    print(f"Đã lưu manifest: {manifest_path}")
    print(f"Hoàn tất cắt ảnh! Đã lưu {saved_count} frame khác biệt.")
    return frame_records if return_records else saved_frames
