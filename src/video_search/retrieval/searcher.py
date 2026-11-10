"""Hybrid vector + BM25 search over fused video chunks."""

import argparse
import json
import pickle
import re
from datetime import datetime
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


RETRIEVAL_DIR = Path(__file__).resolve().parents[3] / "data"
DATA_DIR = RETRIEVAL_DIR / "search_results"
CHROMA_DIR = RETRIEVAL_DIR / "indexes" / "chroma"
BM25_PATH = RETRIEVAL_DIR / "indexes" / "bm25" / "bm25_index.pkl"
COLLECTION_NAME = "video_chunks"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K = 10
RRF_K = 60


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def load_bm25() -> dict:
    if not BM25_PATH.exists():
        raise FileNotFoundError(f"Missing BM25 index: {BM25_PATH}")
    return pickle.loads(BM25_PATH.read_bytes())


def vector_search(query: str, top_k: int) -> list[dict]:
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)
    query_embedding = model.encode([query]).tolist()
    result = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    matches = []
    ids = result.get("ids", [[]])[0]
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    for rank, (chunk_id, document, metadata, distance) in enumerate(
        zip(ids, documents, metadatas, distances), start=1
    ):
        matches.append(
            {
                "chunk_id": int(chunk_id),
                "document": document,
                "metadata": metadata,
                "score": distance,
                "rank": rank,
            }
        )
    return matches


def bm25_search(query: str, index: dict, top_k: int) -> list[dict]:
    scores = index["bm25"].get_scores(tokenize(query))
    ranked_indexes = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    matches = []
    for rank, item_index in enumerate(ranked_indexes, start=1):
        chunk = index["chunks"][item_index]
        matches.append(
            {
                "chunk_id": int(chunk["chunk_id"]),
                "document": chunk["combined_text"],
                "metadata": {
                    "start": chunk["start"],
                    "end": chunk["end"],
                    "duration": chunk["duration"],
                },
                "score": float(scores[item_index]),
                "rank": rank,
            }
        )
    return matches


def hybrid_search(query: str, top_k: int = TOP_K) -> list[dict]:
    bm25_index = load_bm25()
    vector_results = vector_search(query, top_k)
    bm25_results = bm25_search(query, bm25_index, top_k)

    merged = {}
    for result in vector_results:
        chunk_id = result["chunk_id"]
        merged.setdefault(chunk_id, {**result, "rrf_score": 0.0})
        merged[chunk_id]["rrf_score"] += 1 / (RRF_K + result["rank"])
        merged[chunk_id]["vector_rank"] = result["rank"]

    for result in bm25_results:
        chunk_id = result["chunk_id"]
        merged.setdefault(chunk_id, {**result, "rrf_score": 0.0})
        merged[chunk_id]["rrf_score"] += 1 / (RRF_K + result["rank"])
        merged[chunk_id]["bm25_rank"] = result["rank"]
        if "document" not in merged[chunk_id] or not merged[chunk_id]["document"]:
            merged[chunk_id]["document"] = result["document"]
        if "metadata" not in merged[chunk_id] or not merged[chunk_id]["metadata"]:
            merged[chunk_id]["metadata"] = result["metadata"]

    return sorted(merged.values(), key=lambda r: r["rrf_score"], reverse=True)[:top_k]


def print_results(query: str, results: list[dict]) -> None:
    print(f"\nQuery: {query}")
    print(f"Results: {len(results)}\n")
    for rank, result in enumerate(results, start=1):
        metadata = result["metadata"]
        start = float(metadata["start"])
        end = float(metadata["end"])
        print(f"[{rank}] Chunk {result['chunk_id']} | {start:.3f}s - {end:.3f}s | RRF {result['rrf_score']:.6f}")
        print(result["document"])
        print("-" * 80)


def save_results(query: str, results: list[dict], top_k: int, output_dir: Path) -> None:
    """Ghi kết quả search ra results.json + results.md trong output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "query": query,
        "top_k": top_k,
        "num_results": len(results),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "results": [
            {
                "rank": rank,
                "chunk_id": r["chunk_id"],
                "start": float(r["metadata"]["start"]),
                "end": float(r["metadata"]["end"]),
                "duration": float(r["metadata"]["duration"]),
                "rrf_score": round(r["rrf_score"], 6),
                "vector_rank": r.get("vector_rank"),
                "bm25_rank": r.get("bm25_rank"),
                "document": r["document"],
            }
            for rank, r in enumerate(results, start=1)
        ],
    }

    json_path = output_dir / "results.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# Search Results",
        "",
        f"**Query:** {query}  ",
        f"**Top-K:** {top_k}  ",
        f"**Results:** {len(results)}  ",
        f"**Time:** {payload['timestamp']}",
        "",
        "---",
        "",
    ]
    for r in payload["results"]:
        md_lines.append(
            f"## [{r['rank']}] Chunk {r['chunk_id']} | "
            f"{r['start']:.3f}s → {r['end']:.3f}s | RRF {r['rrf_score']:.6f}"
        )
        md_lines.append("")
        md_lines.append(f"- vector_rank: {r['vector_rank']}  \n- bm25_rank: {r['bm25_rank']}")
        md_lines.append("")
        md_lines.append("```")
        md_lines.append(r["document"])
        md_lines.append("```")
        md_lines.append("")

    md_path = output_dir / "results.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"\n Saved: {json_path}")
    print(f"Saved: {md_path}")


def main() -> None:                        # ← CHỈ 1 hàm main() duy nhất
    parser = argparse.ArgumentParser(description="Hybrid ChromaDB + BM25 search with RRF.")
    parser.add_argument("query", nargs="?", help="Question to search for.")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="Number of final results.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_DIR,
        help="Directory to save results.json + results.md.",
    )
    args = parser.parse_args()

    query = args.query or input("Question: ").strip()
    if not query:
        raise ValueError("A non-empty question is required.")

    print("Loading indexes...")
    results = hybrid_search(query, top_k=args.top_k)
    print_results(query, results)
    save_results(query, results, args.top_k, args.output_dir)


if __name__ == "__main__":
    main()