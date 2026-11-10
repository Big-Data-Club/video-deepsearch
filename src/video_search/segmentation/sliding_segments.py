"""Original production segment-count sliding window."""
def chunk_segments(segments, size=20, overlap=10):
    """Twenty Whisper segments per chunk, advancing ten; keep the final partial chunk."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Use size > 0 and 0 <= overlap < size.")
    chunks = []
    for start in range(0, len(segments), size - overlap):
        end = min(start + size, len(segments))
        window = segments[start:end]
        chunks.append({"chunk_id": len(chunks),
                       "start": min(s["start"] for s in window),
                       "end": max(s["end"] for s in window),
                       "text": " ".join(s["text"].strip() for s in window)})
        if end == len(segments):
            break  # No redundant overlap-only chunk after the last full window.
    return chunks


# 4. Two search methods

