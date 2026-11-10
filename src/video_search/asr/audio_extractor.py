from moviepy import VideoFileClip
import os
from pydub import AudioSegment
from pydub.utils import mediainfo

def extract_audio(video_path, audio_path):
    video = VideoFileClip(video_path)
    video.audio.write_audiofile(audio_path)
    video.close()

def audio_batching(input_file,output_dir,max_size_mb=50):
    """Export 16 kHz mono MP3 batches, preserving source timestamps."""
    if max_size_mb <= 0:
        raise ValueError("max_size_mb must be positive.")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    audio = AudioSegment.from_file(input_file)
    #chia batch theo kích thước file
    file_size = os.path.getsize(input_file)
    target_size = max_size_mb * 1024 * 1024
    total_length = len(audio)
    chunk_length_ms = max(1, int((target_size / file_size) * total_length)) if file_size > target_size else total_length
    batches = []
    start_time = 0
    chunk_index = 1
    #tạo nhiều file audio nhỏ
    while start_time < total_length:
        end_time = min(start_time + chunk_length_ms, total_length)
        output_filename = f"{output_dir}/{chunk_index}.mp3"
        # Check the actual file size before accepting the batch.
        while True:
            chunk = audio[start_time:end_time]
            chunk.export(output_filename, format="mp3", bitrate="128k",
                         parameters=["-ar", "16000", "-ac", "1", "-map", "0:a"]).close()
            if os.path.getsize(output_filename) <= target_size:
                break
            if end_time - start_time <= 1:
                raise ValueError("max_size_mb is too small for an MP3 batch.")
            chunk_length_ms = max(1, (end_time - start_time) // 2)
            end_time = start_time + chunk_length_ms
        print(f"Output: {output_filename} ({len(chunk)/1000:.2f} seconds)")
        batches.append({"path": output_filename, "start": start_time / 1000, "end": end_time / 1000})
        start_time = end_time
        chunk_index += 1

    return batches
