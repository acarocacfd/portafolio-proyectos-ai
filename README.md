# AI Projects Portfolio

Four local-first Python projects demonstrating practical AI engineering with Ollama, Qwen, Nemotron, retrieval-augmented generation, agent orchestration, and browser automation.

## Projects

| Project | What it demonstrates | Main stack |
| --- | --- | --- |
| [Chat with your PDFs](chat_with_pdfs/) | Private document chat with hybrid retrieval, RRF, reranking, citations, and a Streamlit UI | Nemotron, ChromaDB, Sentence Transformers, BM25, Streamlit |
| [RAG system](rag/) | Token chunking, dense retrieval, cross-encoder reranking, and retrieval evaluation | Qwen, ChromaDB, Sentence Transformers |
| [Multi-agent pipeline](multiagent/) | Planning, concurrent specialist workers, judging, failure detection, and retry | Qwen, Nemotron, LangGraph |
| [Browser agent](browser/) | Guarded action loop for headless web automation | Qwen, Playwright |

All LLM inference uses the local Ollama REST API at `http://localhost:11434`. Private documents, vector databases, screenshots, environments, and secrets are excluded from Git.

## Featured demo

![Local hybrid RAG chat using Nemotron](chat_with_pdfs/assets/chat-demo.png)

## Quick start

Python 3.11 or newer and a running Ollama installation are required.

```powershell
git clone https://github.com/acarocacfd/portafolio-proyectos-ai.git
cd portafolio-proyectos-ai
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r chat_with_pdfs/requirements.txt
streamlit run chat_with_pdfs/app.py
```

Each project has its own README and dependency file with complete setup and usage instructions.

## Tests

Install the dependencies for the projects you want to test, then run:

```powershell
python -m pytest -q
```

Current unit suite: 12 tests. External model calls and browser activity are mocked so unit tests stay deterministic.

