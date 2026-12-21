# Alejandro Caroca — AI Engineering Portfolio

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white) ![Local-first](https://img.shields.io/badge/AI-local--first-00A67E) ![Tests](https://img.shields.io/badge/tests-deterministic-success) ![License](https://img.shields.io/badge/license-pending-lightgrey)

Practical AI engineering projects focused on **retrieval, grounded generation, agent orchestration, browser automation and production-minded ML**. The projects are designed to run locally, keep private data local, expose their decisions in code and remain testable without calling external models during unit tests.

## What I build

| Project | Engineering signal | Stack |
| --- | --- | --- |
| [Chat with your PDFs](chat_with_pdfs/) | Hybrid retrieval, RRF, reranking, citations and grounded answers | Python, Streamlit, ChromaDB, BM25, Nemotron |
| [RAG system](rag/) | Chunking, dense retrieval, cross-encoder reranking and retrieval evaluation | Python, Qwen, ChromaDB, Sentence Transformers |
| [Multi-agent pipeline](multiagent/) | Planning, concurrent workers, judging, failure detection and retry | Python, LangGraph, Qwen, Nemotron |
| [Browser agent](browser/) | Guarded tool loop with bounded execution and screenshots | Python, Playwright, Qwen |
| [MLScience](mlscience/) | Time-series forecasting, API deployment, Prometheus metrics, drift and retraining gates | Python, NumPy, FastAPI, Docker |
| [RackLab PhysicsAI](https://github.com/acarocacfd/NVIDIA) | Geometry-aware 3D surrogate modeling for data-center cooling | PyTorch, VTK, SciPy, PyVista |

## Featured architecture

```mermaid
flowchart TB
    A[Private documents / time series / CFD fields] --> B[Validated ingestion]
    B --> C[Retrieval or feature pipeline]
    C --> D[Model / agent / surrogate]
    D --> E[Evidence, metrics and held-out evaluation]
    E --> F[Local UI or API]
    F --> G[Tests, monitoring and retraining gates]
```

## Featured demo

![Local hybrid RAG chat using Nemotron](chat_with_pdfs/assets/chat-demo.png)

The portfolio includes both LLM applications and classical ML systems because reliable AI engineering is more than calling a model: it is data contracts, evaluation, guardrails, observability and reproducible delivery.

## Quick start

```powershell
git clone https://github.com/acarocacfd/portafolio-proyectos-ai.git
cd portafolio-proyectos-ai
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Each project is independently runnable and has its own README and dependency file. LLM projects use a local Ollama server; no API token is required for the default workflow.

### Run the MLScience demo

```powershell
cd mlscience
python -m pip install -e ".[dev]"
python -m mlscience pipeline --out artifacts
python -m unittest discover -s tests -v
uvicorn mlscience.api:app --host 127.0.0.1 --port 8000
```

### Run the PDF assistant

```powershell
pip install -r chat_with_pdfs/requirements.txt
streamlit run chat_with_pdfs/app.py
```

## Quality bar

- Unit tests mock external model calls and browser actions.
- RAG projects expose retrieval evaluation instead of relying only on generated prose.
- The PDF assistant shows source/page citations and supports abstention.
- The browser agent uses an allow-list of actions, step/time limits and screenshots.
- MLScience uses chronological splits, a baseline, quality gates, API health checks, Prometheus-compatible metrics and PSI drift monitoring.
- Private documents, vector stores, screenshots, model caches and secrets are excluded from Git.

## Repository map

```text
chat_with_pdfs/   grounded private document assistant
rag/              retrieval evaluation playground
multiagent/       planner-workers-judge orchestration
browser/          bounded browser action loop
mlscience/        deployable time-series ML lifecycle
tests/            deterministic unit tests for the portfolio
```

## Status and roadmap

This is an evolving engineering portfolio. Next improvements are real-data evaluation, lightweight demo deployments, model cards, CI coverage per project and reproducible latency/quality reports.

## Author

**Alejandro Caroca Carvajal** — AI/ML engineering, scientific ML and local-first AI systems.

- GitHub: [@acarocacfd](https://github.com/acarocacfd)
- Portfolio repository: [portafolio-proyectos-ai](https://github.com/acarocacfd/portafolio-proyectos-ai)
