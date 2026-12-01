from multiagent import app


def test_planner_normalizes_three_roles(monkeypatch):
    monkeypatch.setattr(
        app,
        "ollama_generate",
        lambda *args, **kwargs: '{"subtasks":[{"task":"a"},{"task":"b"},{"task":"c"}]}',
    )
    result = app.planner({"objective": "test"})
    assert [item["role"] for item in result["subtasks"]] == list(app.ROLES)


def test_judge_retries_empty_worker_once(monkeypatch):
    calls = []

    def fake_worker(task, feedback=""):
        calls.append((task["id"], feedback))
        return {**task, "status": "ok", "output": "recovered", "attempt": 1}

    monkeypatch.setattr(app, "run_worker", fake_worker)
    monkeypatch.setattr(app, "ollama_generate", lambda *args, **kwargs: "final answer")
    state = {
        "objective": "Summarize RAG",
        "outputs": [
            {"id": 1, "role": "researcher", "task": "research", "status": "failed", "output": "", "error": "empty"},
            {"id": 2, "role": "writer", "task": "write", "status": "ok", "output": "valid"},
            {"id": 3, "role": "reviewer", "task": "review", "status": "ok", "output": "valid"},
        ],
    }
    result = app.judge(state)
    assert len(calls) == 1
    assert result["outputs"][0]["attempt"] == 2
    assert result["final"] == "final answer"

