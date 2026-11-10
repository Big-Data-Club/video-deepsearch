"""Original production FFmpeg/SSIM sampler."""
def extract_frames(video_path, thumbnail_dir, config):
    from video_search.embeddings.visual_search import extract_frames as original
    return original(video_path, thumbnail_dir, config)
