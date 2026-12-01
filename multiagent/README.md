# Multi-agent pipeline with LangGraph

A `StateGraph` runs `planner -> workers -> judge`. Qwen creates three JSON subtasks; researcher, writer, and reviewer workers execute concurrently; Nemotron judges the combined work. Failed or empty worker output is logged and retried once with feedback.

## Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r multiagent/requirements.txt
ollama list
$env:QWEN_MODEL = "qwen3-local:latest"
$env:NEMOTRON_MODEL = "hf.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB:Q4_K_M"
```

Use the exact tags shown by `ollama list`.

## Run

```powershell
python -m multiagent.app "Write a 100-word summary about RAG"
```

Example output:

```text
RAG combines retrieval with generation: a search stage selects relevant private knowledge...
```

The test suite deliberately returns an empty worker result and verifies that the judge retries it exactly once.

