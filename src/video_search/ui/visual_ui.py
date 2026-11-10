"""The shared visual result tab for both Streamlit entry points."""
from pathlib import Path

import streamlit as st


def render_visual_search(video, search, jump_to, time_range, answer_callback=None):
    labels = {"transcript": "Speech", "ocr": "Screen text", "visual": "Visual"}
    assets = video.get("visual_assets")
    if not assets:
        st.info("This job is text-only. Enable Build visual search index, then use Resume / rebuild selected job.")
    else:
        st.caption(f"{assets['frame_count']} selected screenshots · {assets['ocr_count']} screen-text records · OCR + SigLIP 2")
    st.caption("Closest matching moments, not confidence percentages. A scene that is absent may still return matches.")
    with st.form("visual_form"):
        query = st.text_input("Search the video", max_chars=500,
                              placeholder="e.g. a person at a whiteboard, a red chart")
        mode = "combined"
        submitted = st.form_submit_button("Search moments", type="primary")
    if submitted:
        for key in ("visual_results", "visual_query", "visual_timings", "visual_result_mode"):
            st.session_state.pop(key, None)
        st.session_state.pop("visual_answer", None)
        if not query.strip():
            st.info("Enter a question or scene description first.")
        else:
            try:
                with st.spinner("Searching screenshots, screen text and speech..."):
                    results, timings = search(query, video, mode, top_k=8)
                st.session_state.update(visual_results=results, visual_query=query,
                                        visual_timings=timings, visual_result_mode=mode)
            except Exception as error:
                st.error(f"Search failed ({type(error).__name__}): {error}")
    if "visual_results" not in st.session_state:
        return
    results = st.session_state["visual_results"]
    timings = st.session_state["visual_timings"]
    st.caption(f"Results for: {st.session_state['visual_query']} · Complete search · {timings['total']:.2f}s")
    for warning in timings.get("warnings", []):
        st.warning(warning)
    if not results:
        st.info("No matching evidence. Try another description or Exact word search.")
    if results and answer_callback:
        if st.button("Answer using matched text"):
            try:
                with st.spinner("Answering from matched speech and screen text..."):
                    st.session_state["visual_answer"] = answer_callback(st.session_state["visual_query"], results)
            except Exception as error:
                st.error(f"Answer request failed ({type(error).__name__}). Search results are still available.")
        if st.session_state.get("visual_answer"):
            st.markdown(st.session_state["visual_answer"])
    for number, result in enumerate(results):
        badges = " · ".join(labels[item] for item in result["modalities"])
        with st.expander(f"{number + 1}. {time_range(result)} · {badges}", expanded=number == 0):
            thumbnail = result.get("thumbnail_path")
            if thumbnail and Path(thumbnail).is_file():
                st.image(thumbnail, caption="Matching sampled frame", width="stretch")
            st.button("Play this moment", key=f"visual_{number}", on_click=jump_to, args=(result["start"],))
            shown = set()
            for evidence in result["evidence"]:
                text = evidence.get("text")
                key = (evidence["modality"], text)
                if text and key not in shown:
                    st.caption(f"{labels[evidence['modality']]} · {time_range(evidence)}")
                    st.text(text)
                    shown.add(key)
            if result["modalities"] == ["visual"]:
                st.caption("Image evidence only; no text-only model is asked to describe this frame.")
