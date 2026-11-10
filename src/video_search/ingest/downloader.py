import os
import yt_dlp
import imageio_ffmpeg

def download_youtube_video(url, output_dir, custom_name=None):
    """
    Tải video từ YouTube bằng yt-dlp và đổi tên theo custom_name.
    """
    print(f"\n Đang xử lý link YouTube: {url}")
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    ffmpeg_exe_path = imageio_ffmpeg.get_ffmpeg_exe()

    # Nếu có custom_name thì lưu file thành <custom_name>.mp4
    out_template = os.path.join(output_dir, f"{custom_name}.%(ext)s") if custom_name else os.path.join(output_dir, '%(title)s.%(ext)s')

    ydl_opts = {
        'format': 'bestvideo[ext=mp4][vcodec^=avc]+bestaudio[ext=m4a]/best[ext=mp4]/best',
        'outtmpl': out_template,
        'merge_output_format': 'mp4',
        'ffmpeg_location': ffmpeg_exe_path,
        'quiet': False,
        'no_warnings': True
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            print("⏳ Đang tải thông tin và video (nếu chưa có sẵn)...")
            info_dict = ydl.extract_info(url, download=True)
            file_path = ydl.prepare_filename(info_dict)
            
            if not file_path.endswith('.mp4'):
                file_path = os.path.splitext(file_path)[0] + '.mp4'
                
            print(f"Đã tải video về tại: {file_path}")
            return file_path
    except Exception as e:
        print(f"Lỗi khi tải video từ YouTube: {e}")
        return None