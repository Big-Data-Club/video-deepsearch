from moviepy import VideoFileClip
import os
from pydub import AudioSegment
from pydub.utils import mediainfo

def extract_audio(video_path, audio_path):
    video = VideoFileClip(video_path)
    video.audio.write_audiofile(audio_path)
    video.close()

def audio_batching(input_file,output_dir,max_size_mb=50):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    audio = AudioSegment.from_file(input_file)
    #chia batch theo kích thước file
    file_size = os.path.getsize(input_file)
    target_size = max_size_mb * 1024 * 1024
    total_length = len(audio)
    chunk_length_ms = int((target_size / file_size) * total_length) if file_size > target_size else total_length
    start_time = 0
    chunk_index = 1
    #tạo nhiều file audio nhỏ
    while start_time < total_length:
        end_time = min(start_time + chunk_length_ms, total_length)
        chunk = audio[start_time:end_time]
        output_filename = f"{output_dir}/chunk_{chunk_index}.mp3"
        chunk.export(output_filename, format="mp3", bitrate="128k")
        print(f"Output: {output_filename} ({len(chunk)/1000:.2f} seconds)")
        start_time = end_time
        chunk_index += 1

