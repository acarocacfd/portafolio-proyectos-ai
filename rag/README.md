# Local RAG system

Loads PDF, Markdown, and text files, creates 500-token chunks with a 50-token overlap, stores local embeddings in ChromaDB, retrieves 10 candidates, reranks them to 3, and asks Qwen through Ollama using only that context.

## Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r rag/requirements.txt
ollama list
$env:QWEN_MODEL = "qwen3-local:latest" # Set this to your installed Qwen tag
```

The first run downloads the embedding and cross-encoder weights. These run locally afterward. Put `.pdf`, `.md`, or `.txt` files in `rag/data/`.

## Run

```powershell
python -m rag.app --ingest rag/data
python -m rag.app --query "What does the document say about retrieval?"
python -m rag.app --evaluate rag/data/evaluation.sample.json
```

Example output:

```text
Ingested 24 chunks
Retrieval first selects ten candidates and the cross-encoder reranks the best three.
Sources: [{"source": "rag/data/guide.md", "chunk": 2}]
```

Edit the five entries in `evaluation.sample.json`. A query is a hit when its expected answer fragment occurs in one of the top-five retrieved chunks.

