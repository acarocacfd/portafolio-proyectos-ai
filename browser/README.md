# Local browser agent

Qwen chooses one browser action at a time and Playwright executes it headlessly. The loop supports `search_web`, `click`, `type_text`, and `read_page`, stops after 15 steps or 60 seconds, and saves a screenshot after every action.

## Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r browser/requirements.txt
playwright install chromium
$env:QWEN_MODEL = "qwen3-local:latest" # Change to the exact local Ollama tag
```

## Run

```powershell
python -m browser.app "Find 'free agents course' and open unit 1"
```

Example output:

```json
[{"step": 1, "action": {"action": "search_web", "query": "free agents course"}}]
```

Screenshots are written to `browser/screenshots/`. Search engines may show consent or bot checks; the agent observes tool errors and can plan a recovery, but the 15-step and 60-second guardrails always apply.

