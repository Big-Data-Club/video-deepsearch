"""Streamlit interface from the production project."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from video_search.pipeline import *

def main():
    st.set_page_config(page_title="Video deep search - 20 / 10", layout="wide")
    st.title("Video deep search")
    st.caption("Search speech, on-screen text and visual scenes together, or find an exact word.")
    with st.sidebar:
        st.header("Groq")
        saved_groq_key = dotenv_values(BASE_DIR / ".env").get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY", "")
        groq_key = st.text_input(
            "Groq API key", type="password", placeholder="gsk_...",
            value=saved_groq_key,
            help="Loaded from the project's local .env file. Sidebar edits affect only this session.",
        )
        st.caption("Saved key loaded from local settings." if saved_groq_key else "Enter a key for this session.")
        model_selection = st.selectbox(
            "Groq LLM model", ["auto", *GROQ_LLM_MODELS],
            format_func=lambda value: "Auto (switch on rate limit)" if value == "auto" else value,
        )
        if model_selection != "auto":
            st.session_state["active_groq_model"] = model_selection
        else:
            st.session_state.setdefault("active_groq_model", GROQ_LLM_MODELS[0])
        st.caption(f"Active model: {st.session_state['active_groq_model']}")
        answer_key = groq_key
        answer_model = model_selection
        summary_key = groq_key
        summary_model = model_selection
        st.divider()
        st.header("Saved jobs")
        st.caption("Jobs are saved automatically on this computer.")
        jobs = saved_jobs()
        selected = st.selectbox("Choose a job", jobs, format_func=job_label) if jobs else None
        open_job = st.button("Open saved job", disabled=not jobs)
        resume_job = st.button("Resume / rebuild selected job", disabled=not jobs,
                               help="Runs processing with the selected transcript and visual settings.")
        if not jobs:
            st.caption("No saved jobs yet.")

    source_type = st.radio(
        "Video source", ["youtube", "local"],
        format_func=lambda value: "YouTube" if value == "youtube" else "Local video",
        horizontal=True,
    )
    with st.expander("Visual indexing (optional)", expanded=True):
        visual_enabled = st.checkbox("Build visual search index", value=True,
                                     help="Applies to processing or Resume / rebuild, never Open saved job. Reuses the saved video.")
        st.caption("YouTube videos are saved once with sound (up to 720p) for processing and playback. SigLIP 2 loads on first visual use.")
        st.caption(f"Frame backend: {SETTINGS.get('frames', {}).get('backend', 'ffmpeg_ssim')} · OCR: {SETTINGS.get('ocr', {}).get('backend', 'ppocr_gpu')} · Embedding: {SETTINGS.get('embedding', {}).get('backend', 'qwen3')} · Vector: {SETTINGS.get('vector', {}).get('backend', 'faiss')}")
        visual_ocr = st.checkbox("Read screen text", value=True, disabled=not visual_enabled)
        visual_interval = st.number_input("Scene check interval (seconds)", min_value=0.5, max_value=30.0,
                                          value=float(SETTINGS.get("frames", {}).get("mse_interval_seconds" if SETTINGS.get("frames", {}).get("backend") == "opencv_mse" else "interval_seconds", 2.0)), step=0.5, disabled=not visual_enabled)
    with st.form("video_form"):
        if source_type == "youtube":
            url = st.text_input("YouTube link", placeholder="https://www.youtube.com/watch?v=...")
            uploaded_video = None
            transcript_mode = st.radio(
                "Transcript source",
                options=["youtube", "parakeet", "whisper"],
                format_func=lambda value: {"youtube": "YouTube subtitles (fast)",
                                           "parakeet": "Local Parakeet v2",
                                           "whisper": "Groq Whisper"}[value],
                horizontal=True,
            )
        else:
            url = ""
            uploaded_video = st.file_uploader(
                "Local video", type=["mp4", "mkv", "mov", "webm", "avi"]
            )
            transcript_mode = st.radio("Transcript source", ["parakeet", "whisper"],
                format_func=lambda value: "Local Parakeet v2 (default)" if value == "parakeet" else "Groq Whisper",
                horizontal=True)
            st.caption("Parakeet v2 runs locally in English. First use downloads the model; transcription needs no API key.")
        process = st.form_submit_button("Process video", type="primary")
    if process or open_job or resume_job:
        try:
            with st.status("Preparing video…", expanded=True) as status:
                if open_job:
                    video = open_saved_job(selected, chunk_segments)
                else:
                    local_video_path = None
                    if resume_job:
                        video_id = selected.name
                        active_source = "local" if video_id.startswith("local_") else "youtube"
                        active_transcript = transcript_mode
                    elif source_type == "local":
                        if uploaded_video is None:
                            raise ValueError("Choose a local video first.")
                        video_id, local_video_path = save_local_video(uploaded_video)
                        active_source, active_transcript = "local", transcript_mode
                    else:
                        video_id = video_id_from_url(url)
                        active_source, active_transcript = "youtube", transcript_mode
                    progress_text = ("Preparing local audio..." if active_source == "local"
                                     else "Preparing video download...")
                    download_bar = st.progress(0.0, text=progress_text)
                    try:
                        video = process_video(
                            video_id, groq_key, active_transcript, status.write,
                            download_bar, local_video_path, visual_enabled, visual_interval, visual_ocr,
                        )
                    finally:
                        download_bar.empty()
                st.session_state["video"] = video
                for key in ("exact_results", "retrieval_results", "answer", "timings", "answer_error",
                            "hybrid_results", "hybrid_answer", "hybrid_timings", "hybrid_error",
                            "visual_results", "visual_query", "visual_timings", "visual_result_mode", "visual_answer"):
                    st.session_state.pop(key, None)
                st.session_state["play_from"] = 0
                st.session_state["seek_count"] = 0
                status.update(label="Job opened" if open_job else "Job saved", state="complete", expanded=False)
            st.rerun()
        except Exception as error:
            message = str(error)
            for secret in (groq_key, answer_key):
                if secret:
                    message = message.replace(secret, "[hidden]")
            st.error(f"{type(error).__name__}: {message}")

    video = st.session_state.get("video")
    if not video:
        st.info("Paste a YouTube link, upload a local video, or open a saved job.")
        st.caption("English transcription · completed video data is cached locally")
        return
    folder, segments = video["folder"], video["segments"]
    st.caption(f"{video['transcript_label']} - {video['chunk_size']}/{video['chunk_overlap']} chunking")
    st.caption(f"Video {video['id']} · {len(segments)} transcript segments · {len(video['chunks'])} chunks · {folder}")
    st.caption(f"Compute: {video['device']} ? {video['precision']} ? models reused across searches")
    if video.get("visual_error"):
        st.warning(video["visual_error"])
    if video["overlength"] is None:
        st.caption("Saved files opened without loading AI models. First semantic search loads the models.")
    if video["overlength"]:
        st.warning(f"{video['overlength']} chunks exceed the embedding token limit. Their full text is kept, "
                   "but embeddings only see the beginning of those chunks.")
    player_column, summary_column = st.columns([1.1, 1])
    with player_column:
        with st.container(key=f"player_{video['id']}_{st.session_state.get('seek_count', 0)}"):
            play_from = st.session_state.get("play_from", 0)
            autoplay = bool(st.session_state.get("seek_count", 0))
            local_path = video.get("local_video_path")
            if local_path and Path(local_path).is_file():
                st.video(str(local_path), start_time=play_from, autoplay=autoplay)
            elif video.get("source_type") == "youtube":
                st.info("This older job has no saved playback video. Use Resume / rebuild selected job to download it.")
                youtube_player(video["id"], play_from, autoplay=autoplay)
            else:
                st.warning("The saved local video is missing. Restore its source file, then reopen this job.")
            st.caption(f"Player position: {time_range({'start': play_from, 'end': play_from})[:5]}")
    with summary_column:
        st.subheader("Summary")
        summary_path = video["summary_path"]
        if st.button("Generate / retry summary", disabled=not summary_key):
            try:
                with st.status("Generating summary…") as status:
                    client = GroqModelClient(summary_key, model_selection, status.write)
                    save_text(summary_path, summarize_transcript(segments, client, summary_model, status.write))
                    status.update(label="Summary saved", state="complete")
            except Exception as error:
                message = str(error).replace(summary_key, "[hidden]") if summary_key else str(error)
                st.error(f"Summary failed ({type(error).__name__}): {message}")
        with st.container(height=260):
            if summary_path.exists():
                st.markdown(summary_path.read_text(encoding="utf-8"))
            else:
                st.info("Summary not saved yet. Click Generate / retry summary.")

    visual_tab, exact_tab = st.tabs(["Complete search", "Exact word search"])
    with visual_tab:
        render_visual_search(video, combined_search, jump_to, time_range,
                             answer_callback=(lambda q, rows: answer_complete_search(q, rows, answer_key, answer_model))
                             if answer_key else None)
    with exact_tab:
        with st.form("exact_form"):
            exact_query = st.text_input("Word or phrase", max_chars=500, placeholder="e.g. word RAM")
            exact_submit = st.form_submit_button("Find exact matches")
        if exact_submit:
            st.session_state["exact_results"] = exact_search(exact_query, segments)
            st.session_state["exact_limit"] = 20
        if "exact_results" in st.session_state:
            results = st.session_state["exact_results"]
            limit = st.session_state.get("exact_limit", 20)
            st.caption(f"{len(results)} matching moments · case-insensitive whole-word / phrase matching")
            if not results:
                st.info("No exact matches. Try another term or retrieval search.")
            for i, result in enumerate(results[:limit]):
                st.button(f"Jump to {time_range(result)}", key=f"exact_{i}", on_click=jump_to, args=(result["start"],))
                st.text(result["text"])
            if len(results) > limit and st.button("Show 20 more matches"):
                st.session_state["exact_limit"] = limit + 20
                st.rerun()


if __name__ == "__main__":
    main()
