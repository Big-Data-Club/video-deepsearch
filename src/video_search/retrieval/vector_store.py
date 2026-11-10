"""FAISS IP and Chroma cosine behind the original index API.

Chroma snapshots persist vectors in a portable NPZ file at the index path.
On load Chroma builds a private collection, avoiding global chunk IDs and live
SQLite handles inside transactional visual build directories.
"""
from pathlib import Path
import uuid
import numpy as np
from video_search.settings import choice

def backend():
    return choice("vector", "backend", "faiss", {"faiss", "chroma"})

def normalize(vectors):
    values = np.array(vectors, dtype="float32", order="C", copy=True)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected nonempty finite vectors")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero embedding vector")
    return values / norms

class ChromaIndex:
    def __init__(self, vectors):
        import chromadb
        self.vectors = normalize(vectors)
        self.ntotal, self.d = self.vectors.shape
        self.client = chromadb.EphemeralClient()
        self.collection = self.client.create_collection(
            name="idx-" + uuid.uuid4().hex, metadata={"hnsw:space": "cosine"})
        for start in range(0, self.ntotal, 1000):
            end = min(self.ntotal, start + 1000)
            self.collection.add(ids=[str(i) for i in range(start, end)],
                                embeddings=self.vectors[start:end].tolist())

    def search(self, queries, top_k):
        queries = normalize(queries)
        if queries.shape[1] != self.d:
            raise ValueError("Query/index dimension mismatch")
        result = self.collection.query(query_embeddings=queries.tolist(),
            n_results=min(top_k, self.ntotal), include=["distances"])
        return (1 - np.asarray(result["distances"], dtype="float32"),
                np.asarray(result["ids"], dtype="int64"))

    def close(self):
        if self.collection is not None:
            self.client.delete_collection(self.collection.name)
            self.collection = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

def build_index(vectors):
    values = normalize(vectors)
    if backend() == "chroma":
        return ChromaIndex(values)
    import faiss
    index = faiss.IndexFlatIP(values.shape[1])
    index.add(values)
    return index

def save_index(index, path):
    if isinstance(index, ChromaIndex):
        with Path(path).open("wb") as handle:
            np.savez_compressed(handle, vectors=index.vectors, backend="chroma", version=1)
    else:
        import faiss
        faiss.write_index(index, str(path))

def load_index(path):
    with Path(path).open("rb") as handle:
        snapshot = handle.read(2) == b"PK"
    if snapshot:
        if backend() != "chroma":
            raise ValueError("Chroma index found; rebuild for FAISS")
        with np.load(path, allow_pickle=False) as data:
            return ChromaIndex(data["vectors"])
    if backend() != "faiss":
        raise ValueError("FAISS index found; rebuild for Chroma")
    import faiss
    return faiss.read_index(str(path))
