"""Build local vector and lexical indexes for fused retrieval chunks."""

import json
import pickle
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


RETRIEVAL_DIR = Path(__file__).resolve().parents[3] / "data"
DATA_DIR = RETRIEVAL_DIR / "search_results"
CHUNKS_PATH = RETRIEVAL_DIR / "videos" / "legacy_bdc" / "chunks.json"
CHROMA_DIR = RETRIEVAL_DIR / "indexes" / "chroma"
BM25_PATH = RETRIEVAL_DIR / "indexes" / "bm25" / "bm25_index.pkl"
COLLECTION_NAME = "video_chunks"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def tokenize(text: str) -> list[str]:
	return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def load_chunks(path: Path) -> list[dict]:
	chunks = json.loads(path.read_text(encoding="utf-8"))
	if not isinstance(chunks, list) or not chunks:
		raise ValueError(f"No chunks found in {path}")

	prepared = []
	for chunk in chunks:
		combined_text = (
			f"OCR:\n{chunk.get('ocr', '')}\n\n"
			f"ASR:\n{chunk.get('audio', '')}"
		).strip()
		prepared.append({**chunk, "combined_text": combined_text})
	return prepared


def build_chroma(chunks: list[dict], model: SentenceTransformer) -> None:
	client = chromadb.PersistentClient(path=str(CHROMA_DIR))
	collection = client.get_or_create_collection(
		name=COLLECTION_NAME,
		metadata={"hnsw:space": "cosine"},
	)

	documents = [chunk["combined_text"] for chunk in chunks]
	ids = [str(chunk["chunk_id"]) for chunk in chunks]
	embeddings = model.encode(documents, show_progress_bar=True).tolist()
	metadatas = [
		{
			"chunk_id": int(chunk["chunk_id"]),
			"start": float(chunk["start"]),
			"end": float(chunk["end"]),
			"duration": float(chunk["duration"]),
		}
		for chunk in chunks
	]

	collection.upsert(
		ids=ids,
		documents=documents,
		embeddings=embeddings,
		metadatas=metadatas,
	)
	print(f"ChromaDB: indexed {len(chunks)} chunks in {CHROMA_DIR}")


def build_bm25(chunks: list[dict]) -> None:
	tokenized_documents = [tokenize(chunk["combined_text"]) for chunk in chunks]
	index = {
		"bm25": BM25Okapi(tokenized_documents),
		"chunks": chunks,
		"tokenized_documents": tokenized_documents,
	}
	BM25_PATH.parent.mkdir(parents=True, exist_ok=True)
	BM25_PATH.write_bytes(pickle.dumps(index))
	print(f"BM25: indexed {len(chunks)} chunks in {BM25_PATH}")


def main() -> None:
	if not CHUNKS_PATH.exists():
		raise FileNotFoundError(f"Missing input file: {CHUNKS_PATH}")

	DATA_DIR.mkdir(parents=True, exist_ok=True)
	chunks = load_chunks(CHUNKS_PATH)
	print(f"Loading embedding model: {EMBEDDING_MODEL}")
	model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")

	build_chroma(chunks, model)
	build_bm25(chunks)
	print("Indexing complete.")


if __name__ == "__main__":
	main()
