# Chat with your PDFs — local hybrid RAG

A private, local-first learning assistant for PDF, Markdown, TXT, and DOCX files. It combines dense semantic search and BM25 keyword search, merges both rankings with Reciprocal Rank Fusion (RRF), reranks the strongest candidates with a cross-encoder, and asks local Nemotron to answer only from five cited excerpts.

![Chat with your PDFs demo](assets/chat-demo.png)

## Why this retrieval pipeline?

- Page-aware, token-based chunks: 450 tokens with 80-token overlap; PDF chunks never cross pages.
- Incremental ingestion: SHA-256 hashes avoid reprocessing unchanged files.
- Multilingual hybrid retrieval: E5 semantic embeddings recover Spanish/English paraphrases while BM25 preserves exact terms, names, and codes.
- RRF: combines rankings without treating incompatible dense and lexical scores as equivalent.
- Multilingual mMARCO cross-encoder reranking: scores the question and each candidate together before selecting the final five.
- Grounded generation: low temperature, explicit abstention, source/page citations, and visible evidence.
- Conversational search: fast contextual retrieval handles follow-ups without swapping models in VRAM. Optional Qwen rewriting is available for machines with additional capacity.

All document contents, embeddings, and inference stay on the local machine. Hugging Face model weights are downloaded on first use and then cached locally.

## Setup

From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r chat_with_pdfs/requirements.txt
ollama list
```

The installed default is:

```powershell
$env:NEMOTRON_MODEL = "hf.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB:Q4_K_M"
```

Override `NEMOTRON_MODEL`, `OLLAMA_URL`, `EMBED_MODEL`, or `RERANK_MODEL` when needed. Set `USE_LLM_REWRITE=true` and `REWRITE_MODEL` to enable optional LLM query rewriting.

## Run

Make sure Ollama is running, then:

```powershell
streamlit run chat_with_pdfs/app.py
```

Open the local URL shown by Streamlit, upload documents, select **Save and index**, and start asking questions. Private uploads and the persistent vector database are excluded by `.gitignore`.

Example:

```text
Question: ¿Cuál es la diferencia entre precisión y recall?
Answer: La precisión mide... [S1], mientras que recall... [S2].
Sources: notes.pdf, p. 14; notes.pdf, p. 16
```

## Tests

```powershell
python -m pytest tests/test_chat_with_pdfs.py -q
```

The unit tests do not require Ollama or model downloads.

## Privacy and limitations

Do not expose Ollama directly to the public internet. Scanned PDFs require OCR before ingestion. Retrieval quality still depends on document quality; citations let the user inspect the exact evidence instead of blindly trusting the generated answer.

