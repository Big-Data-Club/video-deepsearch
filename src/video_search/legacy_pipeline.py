import os
import sys
import yaml
import argparse


from .utils import (
    start_timer, stop_timer, generate_report, print_summary, 
    parse_md_to_ocr_results, find_video_in_folder
)
from .ocr.frames import extract_frames
from .ocr.local_vlm import VLMEngine
from .ocr.text_filter import filter_and_write
from .ingest.downloader import download_youtube_video

from .config import load_config

def main():
    parser = argparse.ArgumentParser(description="Tool xử lý video thành văn bản bằng VLM.")
    parser.add_argument('mode', nargs='?', default='all', 
                        choices=['all', 'frame', 'ocr', 'filter'],
                        help="Chế độ chạy: all (mặc định), frame, ocr, filter")
    parser.add_argument('video', nargs='?', default=None,
                        help="Link YouTube hoặc Tên file video")
    
    args = parser.parse_args()
    config = load_config()
    
    input_videos_dir = os.path.join('data', 'input_videos')
    folder_name = config['paths'].get('folder_name', 'default_video')
    total_start = start_timer()

    # ==========================================
    # 1. XÁC ĐỊNH NGUỒN VIDEO
    # ==========================================
    source = args.video if args.video else config['paths']['video_source']
    video_path = None

    if source.startswith("http://") or source.startswith("https://"):
        video_path = download_youtube_video(source, input_videos_dir, custom_name=folder_name)
    else:
        video_path = find_video_in_folder(
            folder_path=input_videos_dir, 
            video_name=source, 
            direct_path=source
        )
    
    if not video_path or not os.path.exists(video_path):
        print(f"Không tìm thấy hoặc không tải được video: {source}")
        return
    
    print(f"\n BẮT ĐẦU XỬ LÝ VIDEO: {os.path.basename(video_path)} (ID/Folder: {folder_name})")

    # ==========================================
    # CHẶNG 1: TRÍCH XUẤT FRAME
    # ==========================================
    saved_frame_paths = []
    extract_time = 0
    
    if args.mode in ['all', 'frame']:
        print("-" * 50)
        print("BƯỚC 1: TRÍCH XUẤT FRAME TỪ VIDEO")
        temp_frames_dir = config['paths']['temp_frames']
        
        extract_start = start_timer()
        saved_frame_paths = extract_frames(
            video_path=video_path,
            output_dir=temp_frames_dir,
            sample_rate=config['extractor']['frame_interval_seconds'],
            mse_threshold=config['extractor']['mse_threshold'],
            target_folder_name=folder_name
        )
        extract_time = stop_timer(extract_start)
        
        if not saved_frame_paths:
            print("Đã trích xuất được 0 frame. Dừng chương trình!")
            return

    # ==========================================
    # CHẶNG 2: VLM ENGINE (LƯU TỰ ĐỘNG VÀO data/ocr/<folder_name>/)
    # ==========================================
    extracted_data = []
    ocr_time = 0
    
    if args.mode in ['all', 'ocr']:
        print("-" * 50)
        print("BƯỚC 2: TRÍCH XUẤT VĂN BẢN BẰNG VLM 4-BIT")
        
        if not saved_frame_paths:
            target_dir = os.path.join(config['paths']['temp_frames'], folder_name)
            if os.path.exists(target_dir):
                saved_frame_paths = [os.path.join(target_dir, f) for f in os.listdir(target_dir) if f.endswith('.jpg')]
                saved_frame_paths.sort()

        if not saved_frame_paths:
            print("Không tìm thấy frame ảnh nào để chạy VLM. Hãy chạy 'frame' trước!")
            return

        # Tạo sẵn folder data/ocr/<folder_name>/
        ocr_folder = os.path.join('data', 'ocr', folder_name)
        os.makedirs(ocr_folder, exist_ok=True)

        vlm = VLMEngine(
            model_path=config['vlm']['model_path'],
            mmproj_path=config['vlm']['mmproj_path'],
            n_gpu_layers=config['vlm']['n_gpu_layers'],
            n_ctx=config['vlm']['n_ctx']
        )
        
        prompt = config['vlm']['prompt']
        ocr_start = start_timer()
        
        for i, frame_path in enumerate(saved_frame_paths):
            frame_filename = os.path.basename(frame_path)
            print(f"Đang xử lý {frame_filename} ({i+1}/{len(saved_frame_paths)})...")
            text = vlm.extract_text(frame_path, prompt)
            
            item = {
                'filename': frame_filename,
                'text': text,
                'frame_path': frame_path
            }
            extracted_data.append(item)
            
            # Lưu ngay lập tức từng frame dạng txt/md riêng lẻ vào folder data/ocr/<folder_name>/
            single_txt_path = os.path.join(ocr_folder, f"{os.path.splitext(frame_filename)[0]}.md")
            with open(single_txt_path, "w", encoding="utf-8") as f:
                f.write(text)

        # Lưu file tổng hợp ocr_<folder_name>.md vào trong folder data/ocr/<folder_name>/
        master_ocr_path = os.path.join(ocr_folder, f"ocr_{folder_name}.md")
        with open(master_ocr_path, "w", encoding="utf-8") as f:
            f.write(f"# KẾT QUẢ OCR VLM: {folder_name}\n\n")
            for item in extracted_data:
                f.write(f"## File ảnh: {item['filename']}\n")
                f.write(f"**Nội dung:**\n\n{item['text']}\n\n---\n\n")

        print(f" ĐÃ LƯU TOÀN BỘ KẾT QUẢ OCR VÀO: {ocr_folder}")
        ocr_time = stop_timer(ocr_start)

    # ==========================================
    # CHẶNG 3: LỌC TRÙNG LẶP
    # ==========================================
    filtered_data = []
    filter_time = 0
    
    if args.mode in ['all', 'filter']:
        print("-" * 50)
        print("BƯỚC 3: LỌC TRÙNG LẶP")
        
        if not extracted_data:
            master_ocr_path = os.path.join('data', 'ocr', folder_name, f"ocr_{folder_name}.md")
            extracted_data = parse_md_to_ocr_results(master_ocr_path)
            
            if not extracted_data:
                print(f"Không tìm thấy dữ liệu OCR tại {master_ocr_path}. Hãy chạy 'ocr' trước!")
                return
        
        filter_start = start_timer()
        filtered_data = filter_and_write(
            ocr_results=extracted_data, 
            similarity_threshold=0.85,
            custom_name=folder_name
        )
        filter_time = stop_timer(filter_start)

    # ==========================================
    # CHẶNG 4: BÁO CÁO
    # ==========================================
    total_time = stop_timer(total_start)
    
    generate_report(
        video_path=video_path,
        num_frames=len(saved_frame_paths) if saved_frame_paths else len(extracted_data),
        extract_time=extract_time,
        ocr_time=ocr_time,
        total_ocr_frames=extracted_data if extracted_data else filtered_data,
        filter_time=filter_time,
        total_time=total_time
    )
    
    print_summary(
        extract_time=extract_time,
        ocr_time=ocr_time,
        filter_time=filter_time,
        total_time=total_time,
        final_frame_count=len(filtered_data) if filtered_data else len(extracted_data)
    )

if __name__ == "__main__":
    main()