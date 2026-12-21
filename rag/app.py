"""Local RAG pipeline: ingest, retrieve, rerank, and answer with Ollama."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import requests


OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen3-local:latest")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANK_MODEL = os.getenv(
    "RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    index: int


def load_documents(data_dir: Path) -> list[tuple[str, str]]:
    """Load Markdown, text, and PDF documents as (source, text) pairs."""
    documents: list[tuple[str, str]] = []
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8")
        elif path.suffix.lower() == ".pdf":
            from pypdf import PdfReader

            text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
        else:
            continue
        if text.strip():
            documents.append((str(path), text.strip()))
    return documents


def chunk_text(
    text: str,
    tokenizer: object,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[str]:
    """Split text by model tokens, retaining an exact token overlap."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    step = chunk_size - overlap
    chunks: list[str] = []
    for start in range(0, len(token_ids), step):
        window = token_ids[start : start + chunk_size]
        if not window:
            break
        chunks.append(tokenizer.decode(window, skip_special_tokens=True))
        if start + chunk_size >= len(token_ids):
            break
    return chunks


class RAGSystem:
    def __init__(
        self,
        persist_dir: Path = Path("rag/chroma_db"),
        collection_name: str = "documents",
    ) -> None:
        import chromadb
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.reranker = CrossEncoder(RERANK_MODEL)
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection = self.client.get_or_create_collection(
            collection_name, metadata={"hnsw:space": "cosine"}
        )

    def ingest(self, data_dir: Path) -> int:
        chunks: list[Chunk] = []
        for source, text in load_documents(data_dir):
            for index, value in enumerate(chunk_text(text, self.embedder.tokenizer)):
                chunks.append(Chunk(value, source, index))
        if not chunks:
            raise ValueError(f"No supported documents found in {data_dir}")

        embeddings = self.embedder.encode(
            [chunk.text for chunk in chunks], normalize_embeddings=True
        ).tolist()
        ids = [f"{Path(c.source).resolve()}::{c.index}" for c in chunks]
        self.collection.upsert(
            ids=ids,
            documents=[c.text for c in chunks],
            embeddings=embeddings,
            metadatas=[{"source": c.source, "chunk": c.index} for c in chunks],
        )
        return len(chunks)

    def retrieve(self, query: str, top_k: int = 10) -> list[dict]:
        query_embedding = self.embedder.encode([query], normalize_embeddings=True)[0]
        count = self.collection.count()
        if count == 0:
            return []
        result = self.collection.query(
            query_embeddings=[query_embedding.tolist()], n_results=min(top_k, count)
        )
        return [
            {"text": text, "metadata": metadata, "distance": distance}
            for text, metadata, distance in zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]

    def rerank(self, query: str, chunks: Sequence[dict], top_k: int = 3) -> list[dict]:
        if not chunks:
            return []
        scores = self.reranker.predict([(query, chunk["text"]) for chunk in chunks])
        ranked = sorted(
            ({**chunk, "rerank_score": float(score)} for chunk, score in zip(chunks, scores)),
            key=lambda item: item["rerank_score"],
            reverse=True,
        )
        return ranked[:top_k]

    def generate(self, query: str, chunks: Sequence[dict]) -> str:
        context = "\n\n".join(chunk["text"] for chunk in chunks)
        prompt = f"Answer using only context: {context}\nQuestion: {query}"
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": QWEN_MODEL, "prompt": prompt, "stream": False},
            timeout=120,
        )
        response.raise_for_status()
        return response.json()["response"].strip()

    def ask(self, query: str) -> tuple[str, list[dict]]:
        retrieved = self.retrieve(query, top_k=10)
        ranked = self.rerank(query, retrieved, top_k=3)
        if not ranked:
            return "No relevant context found.", []
        return self.generate(query, ranked), ranked


def evaluate_retrieval(system: RAGSystem, samples: Iterable[dict]) -> dict:
    """Measure whether an expected answer fragment occurs in the top five chunks."""
    results = []
    for sample in samples:
        retrieved = system.retrieve(sample["query"], top_k=5)
        expected = sample["expected"].casefold()
        hit = any(expected in item["text"].casefold() for item in retrieved)
        results.append({"query": sample["query"], "hit@5": hit})
    return {
        "hit_rate@5": sum(item["hit@5"] for item in results) / len(results)
        if results
        else 0.0,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Local ChromaDB RAG system")
    parser.add_argument("--ingest", type=Path, help="Directory containing PDF/MD/TXT files")
    parser.add_argument("--query", help="Question to answer")
    parser.add_argument("--evaluate", type=Path, help="JSON file with 5 query/expected items")
    parser.add_argument("--db", type=Path, default=Path("rag/chroma_db"))
    args = parser.parse_args()
    system = RAGSystem(args.db)
    if args.ingest:
        print(f"Ingested {system.ingest(args.ingest)} chunks")
    if args.query:
        answer, sources = system.ask(args.query)
        print(answer)
        print("Sources:", json.dumps([s["metadata"] for s in sources], indent=2))
    if args.evaluate:
        samples = json.loads(args.evaluate.read_text(encoding="utf-8"))
        if len(samples) != 5:
            raise ValueError("Evaluation file must contain exactly 5 samples")
        print(json.dumps(evaluate_retrieval(system, samples), indent=2))


if __name__ == "__main__":
    main()

