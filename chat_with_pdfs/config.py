"""Central configuration, overridable with environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    llm_model: str = os.getenv(
        "NEMOTRON_MODEL", "hf.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB:Q4_K_M"
    )
    rewrite_model: str = os.getenv(
        "REWRITE_MODEL", "qwen2.5:1.5b-instruct-q4_K_M"
    )
    use_llm_rewrite: bool = os.getenv("USE_LLM_REWRITE", "false").lower() == "true"
    embedding_model: str = os.getenv(
        "EMBED_MODEL", "intfloat/multilingual-e5-small"
    )
    reranker_model: str = os.getenv(
        "RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    )
    query_prefix: str = os.getenv("EMBED_QUERY_PREFIX", "query: ")
    document_prefix: str = os.getenv("EMBED_DOCUMENT_PREFIX", "passage: ")
    data_dir: Path = Path(os.getenv("CHATPDF_DATA_DIR", "chat_with_pdfs/data"))
    storage_dir: Path = Path(os.getenv("CHATPDF_STORAGE_DIR", "chat_with_pdfs/storage"))
    chunk_tokens: int = int(os.getenv("CHUNK_TOKENS", "450"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "80"))
    dense_candidates: int = 30
    lexical_candidates: int = 30
    rerank_candidates: int = 20
    final_contexts: int = 5
    max_upload_mb: int = 50

