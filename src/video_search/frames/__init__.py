def extract_frames(video_path, thumbnail_dir, config):
    if config.frame_backend == "opencv_mse":
        from .opencv_mse import extract_frames as run
    else:
        from .ffmpeg_ssim import extract_frames as run
    return run(video_path, thumbnail_dir, config)
