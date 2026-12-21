"""Hybrid dense/lexical retrieval, reciprocal-rank fusion, and reranking."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Sequence

from .config import Settings
from .ingestion import Chunk, chunk_units, content_hash, load_file


def tokenize_lexical(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60
) -> list[tuple[str, float]]:
    """Merge heterogeneous rankings without comparing incompatible raw scores."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class HybridRetriever:
    def __init__(self, settings: Settings) -> None:
        import chromadb
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.settings = settings
        settings.storage_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = SentenceTransformer(settings.embedding_model)
        self.reranker = CrossEncoder(settings.reranker_model)
        client = chromadb.PersistentClient(path=str(settings.storage_dir / "chroma"))
        self.collection = client.get_or_create_collection(
            "chat_documents", metadata={"hnsw:space": "cosine"}
        )
        self.manifest_path = settings.storage_dir / "manifest.json"

    def _manifest(self) -> dict[str, str]:
        if not self.manifest_path.exists():
            return {}
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def ingest_directory(self, directory: Path | None = None) -> dict:
        directory = directory or self.settings.data_dir
        directory.mkdir(parents=True, exist_ok=True)
        manifest = self._manifest()
        ingested = skipped = chunks_added = 0
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".pdf", ".md", ".txt", ".docx"}:
                continue
            source = path.relative_to(directory).as_posix()
            digest = content_hash(path)
            if manifest.get(source) == digest:
                skipped += 1
                continue
            chunks = chunk_units(
                load_file(path, source),
                self.embedder.tokenizer,
                self.settings.chunk_tokens,
                self.settings.chunk_overlap,
            )
            self.collection.delete(where={"source": source})
            if chunks:
                self._upsert(chunks)
                chunks_added += len(chunks)
            manifest[source] = digest
            ingested += 1
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return {"ingested": ingested, "skipped": skipped, "chunks": chunks_added}

    def _upsert(self, chunks: list[Chunk]) -> None:
        embeddings = self.embedder.encode(
            [self.settings.document_prefix + chunk.text for chunk in chunks],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()
        metadatas = [
            {
                "source": chunk.source,
                "page": chunk.page if chunk.page is not None else -1,
                "chunk": chunk.index,
            }
            for chunk in chunks
        ]
        self.collection.upsert(
            ids=[chunk.id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def retrieve(self, query: str) -> list[dict]:
        count = self.collection.count()
        if count == 0:
            return []
        all_data = self.collection.get(include=["documents", "metadatas"])
        by_id = {
            item_id: {"id": item_id, "text": text, "metadata": metadata}
            for item_id, text, metadata in zip(
                all_data["ids"], all_data["documents"], all_data["metadatas"]
            )
        }

        query_vector = self.embedder.encode(
            [self.settings.query_prefix + query], normalize_embeddings=True
        )[0]
        dense = self.collection.query(
            query_embeddings=[query_vector.tolist()],
            n_results=min(self.settings.dense_candidates, count),
        )
        dense_ids = dense["ids"][0]

        corpus_ids = list(by_id)
        from rank_bm25 import BM25Okapi

        bm25 = BM25Okapi([tokenize_lexical(by_id[item_id]["text"]) for item_id in corpus_ids])
        lexical_scores = bm25.get_scores(tokenize_lexical(query))
        lexical_ids = [
            corpus_ids[index]
            for index in sorted(
                range(len(corpus_ids)), key=lambda i: lexical_scores[i], reverse=True
            )[: self.settings.lexical_candidates]
        ]

        fused = reciprocal_rank_fusion([dense_ids, lexical_ids])
        candidates = [by_id[item_id] for item_id, _ in fused[: self.settings.rerank_candidates]]
        scores = self.reranker.predict([(query, item["text"]) for item in candidates])
        ranked = sorted(
            ({**item, "score": float(score)} for item, score in zip(candidates, scores)),
            key=lambda item: item["score"],
            reverse=True,
        )
        return ranked[: self.settings.final_contexts]

