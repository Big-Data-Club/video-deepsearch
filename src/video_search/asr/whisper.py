import os
import sys
from groq import Groq
from dotenv import load_dotenv
from ..ingest.yt_downloader import download_video
from .audio import extract_audio
from .audio import audio_batching
from pathlib import Path
from ..segmentation.sliding_window import chunking
from openai import OpenAI
sys.stdout.reconfigure(encoding='utf-8')

load_dotenv()

# CONFIG
url = "https://youtu.be/dMWd-jX1Gag?si=QbLPfPlGCfXQxWzY"
batch_size_mb = 15

groq_api_key = os.environ.get("GROQ_API_KEY", "")
whisper_model = "whisper-large-v3"
whisper_temp = 0
whisper_format = "verbose_json"
whisper_lang = "en"

llm_base_url = os.environ.get("OPENAI_BASE_URL", "http://localhost:8317/v1")
llm_api_key = os.environ.get("OPENAI_API_KEY", "")
llm_model = "gemini-3-flash"   # hoặc model khác trong danh sách /v1/models
prompt_instruction = "You are an experienced Indian course seller and creator on Youtube. Your job is to read this lecture transcript and extract all the information and knowledge to write a detailed content sheet. In the top will be a small simple TLDR summary. Use short,comprehendsive language and make it easy to understand but do not dumb it down. Only use pure text:\n "

client = Groq(api_key=groq_api_key) if groq_api_key else Groq()
base_dir = str(Path(__file__).resolve().parents[3] / "data" / "videos" / "legacy_bdc")
os.makedirs(base_dir, exist_ok=True)

# 2. Set up paths
video_path = os.path.join(base_dir, "video.mp4")
audio_path = os.path.join(base_dir, "audio.mp3")
audio_folder = os.path.join(base_dir, "audio")

# 3. Download video
if not os.path.exists(video_path):
  print("Downloading video...")
  download_video(url, video_path)

# 4. Extract audio
if not os.path.exists(audio_path):
  print("Extracting audio...")
  extract_audio(video_path, audio_path)

# 4.1.Audio batching
audio_batching(audio_path, audio_folder, batch_size_mb)


# 5. Transcribe with Groq
print("Transcribing audio...")
full_transcript = ""
all_segments = []
folder = Path(audio_folder)
for file_path in folder.iterdir():
    if file_path.is_file():
        file_path = str(file_path)
        with open(file_path, "rb") as file:
            transcription = client.audio.transcriptions.create(
            file=(file_path, file.read()),
            model=whisper_model,
            temperature=whisper_temp,
            response_format=whisper_format,
            language=whisper_lang
        )
        print(transcription)
        full_transcript += transcription.text + "\n"
        for seg in transcription.segments:              # ← THÊM 4 DÒNG NÀY
            all_segments.append({
                "start": seg["start"],
                "end":   seg["end"],
                "text":  seg["text"].strip()
            })

# 6. Summarize
print("Summarizing...")
content = prompt_instruction + full_transcript

openai_client = OpenAI(
    base_url=llm_base_url,  
    api_key=llm_api_key         
)

response = openai_client.chat.completions.create(
    model=llm_model,     
    messages=[
        {"role": "user", "content": content}
    ]
)

summary = response.choices[0].message.content or ""
result_path = os.path.join(base_dir, "result.md")

def fmt(s: float) -> str:
    return f"{int(s // 60):02d}:{s % 60:06.3f}"

lines = ["# Audio2Text Result", "", "## Transcript", ""]
for seg in all_segments:
    lines.append(f"**[{fmt(seg['start'])} → {fmt(seg['end'])}]** {seg['text']}")
    lines.append("")
lines.append("## Summary")
lines.append("")
lines.append(summary)

with open(result_path, "w", encoding="utf-8") as result_file:
    result_file.write("\n".join(lines))

print(summary)
print(f"Saved result to: {result_path}")
