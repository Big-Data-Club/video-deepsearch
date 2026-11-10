import os
import re
import yaml
import Levenshtein
from ..config import load_config

def clean(ocr_results, debug=True):
    """
    Làm sạch văn bản OCR: loại bỏ dòng trống, ký tự rác trùng lặp và chuỗi thừa.
    """
    cleaned_data = []
    for item in ocr_results:
        text = item.get('text', '')
        lines = text.splitlines()
        clean_lines = []
        for line in lines:
            line_str = line.strip()
            if not line_str:
                continue
            # Bỏ qua các chuỗi lặp rác dạng 00000..., 100% hoặc ký tự hệ thống
            if re.match(r'^[0-9\.\%\s]+$', line_str) and len(line_str) > 10:
                continue
            clean_lines.append(line_str)
        
        cleaned_item = item.copy()
        cleaned_item['text'] = "\n".join(clean_lines)
        cleaned_data.append(cleaned_item)
    return cleaned_data


def deduplicate(ocr_results, similarity_threshold=0.85, debug=True):
    """
    Lọc trùng lặp nội dung giữa các frame liên tiếp dựa trên Levenshtein Ratio.
    """
    if not ocr_results:
        return []
    
    unique_results = [ocr_results[0]]
    for current in ocr_results[1:]:
        prev_text = unique_results[-1].get('text', '')
        curr_text = current.get('text', '')
        
        if not prev_text and not curr_text:
            continue
            
        ratio = Levenshtein.ratio(prev_text, curr_text)
        if ratio < similarity_threshold:
            unique_results.append(current)
            
    return unique_results


def filter_and_write(ocr_results, similarity_threshold=0.85, debug=True, use_deduplicate=True, custom_name=None):
    print(f"\n BƯỚC LỌC TỔNG HỢP (Clean + Deduplicate + Write)")
    
    if not ocr_results:
        return []
    
    cleaned_results = clean(ocr_results, debug=debug)
    
    if use_deduplicate:
        final_results = deduplicate(cleaned_results, similarity_threshold=similarity_threshold, debug=debug)
    else:
        final_results = cleaned_results
    
    if final_results:
        config = load_config()
        
        video_name = custom_name if custom_name else config['paths'].get('folder_name', 'output')
        
        output_filtered_dir = config['paths'].get('output_filtered_dir', 'data/output_filtered')
        if not os.path.exists(output_filtered_dir):
            os.makedirs(output_filtered_dir, exist_ok=True)
        
        output_content = f"# Kết quả văn bản sau LỌC (Video: {video_name})\n\n"
        output_content += f"- Tổng số frames: {len(final_results)}\n"
        output_content += f"- Đã lọc từ: {len(ocr_results)} frames ban đầu\n\n---\n\n"
        
        for data in final_results:
            filename = data.get('filename', 'frame_00000_00m00s.jpg')
            frame_time = filename.replace('frame_', '').replace('.jpg', '')
            
            if 'start_time' in data and 'end_time' in data:
                start_filename = data['filename']
                end_filename = data.get('end_filename', '')
                
                if end_filename:
                    start_display = start_filename.replace('frame_', '').replace('.jpg', '')
                    end_display = end_filename.replace('frame_', '').replace('.jpg', '')
                    output_content += f"## Thời điểm: {start_display} - {end_display}\n"
                else:
                    output_content += f"## Thời điểm: {frame_time}\n"
            else:
                output_content += f"## Thời điểm: {frame_time}\n"
                
            output_content += f"### File ảnh: {data['filename']}\n"
            output_content += f"**Nội dung:**\n\n{data['text']}\n\n---\n\n"

        output_file_path = os.path.join(output_filtered_dir, f"filtered_{video_name}.md")
        with open(output_file_path, "w", encoding="utf-8") as f:
            f.write(output_content)
        
        print(f"Kết quả đã được lưu tại: {output_file_path}")
    
    return final_results