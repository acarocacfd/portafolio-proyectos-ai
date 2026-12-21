"""Three-stage planner, parallel workers, and judge workflow using local Ollama."""

from __future__ import annotations

import argparse
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Annotated, TypedDict

import requests
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen3-local:latest")
NEMOTRON_MODEL = os.getenv(
    "NEMOTRON_MODEL", "hf.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB:Q4_K_M"
)
ROLES = ("researcher", "writer", "reviewer")
logger = logging.getLogger("multiagent")


class PipelineState(TypedDict, total=False):
    objective: str
    subtasks: list[dict]
    outputs: list[dict]
    final: str


def ollama_generate(model: str, prompt: str, json_mode: bool = False) -> str:
    payload = {"model": model, "prompt": prompt, "stream": False}
    if json_mode:
        payload["format"] = "json"
    response = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=120)
    response.raise_for_status()
    return response.json()["response"].strip()


def planner(state: PipelineState) -> dict:
    prompt = f"""Divide this objective into exactly 3 independent subtasks.
Assign these roles once each: researcher, writer, reviewer.
Return only JSON: {{"subtasks":[{{"id":1,"role":"researcher","task":"..."}}]}}
Objective: {state['objective']}"""
    parsed = json.loads(ollama_generate(QWEN_MODEL, prompt, json_mode=True))
    subtasks = parsed.get("subtasks", [])
    if len(subtasks) != 3:
        raise ValueError("Planner must return exactly three subtasks")
    for index, (task, role) in enumerate(zip(subtasks, ROLES), start=1):
        task["id"], task["role"] = index, role
    return {"subtasks": subtasks}


def run_worker(subtask: dict, feedback: str = "") -> dict:
    model = QWEN_MODEL if subtask["role"] in {"researcher", "writer"} else NEMOTRON_MODEL
    prompt = (
        f"You are the {subtask['role']}. Execute this subtask for the overall goal.\n"
        f"Subtask: {subtask['task']}\nFeedback from judge: {feedback or 'none'}"
    )
    try:
        output = ollama_generate(model, prompt)
        if not output.strip():
            raise ValueError("worker returned empty text")
        return {**subtask, "output": output, "status": "ok", "attempt": 1}
    except Exception as exc:  # A failure is state for the judge, not a graph crash.
        logger.exception("Worker %s failed: %s", subtask["id"], exc)
        return {**subtask, "output": "", "status": "failed", "error": str(exc), "attempt": 1}


def workers(state: PipelineState) -> dict:
    outputs: list[dict] = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(run_worker, task): task for task in state["subtasks"]}
        for future in as_completed(futures):
            outputs.append(future.result())
    return {"outputs": sorted(outputs, key=lambda item: item["id"])}


def judge(state: PipelineState) -> dict:
    outputs = list(state["outputs"])
    for index, item in enumerate(outputs):
        if item.get("status") != "ok" or not item.get("output", "").strip():
            feedback = f"Previous attempt failed ({item.get('error', 'empty output')}). Return complete text."
            logger.warning("Judge retries worker %s once: %s", item["id"], feedback)
            retried = run_worker(item, feedback)
            retried["attempt"] = 2
            outputs[index] = retried

    prompt = f"""You are the final judge. Check the worker outputs for errors and inconsistencies.
Synthesize the best final answer for the objective. If an output still failed, work with the valid evidence.
Objective: {state['objective']}
Worker outputs: {json.dumps(outputs, ensure_ascii=False)}"""
    final = ollama_generate(NEMOTRON_MODEL, prompt)
    if not final.strip():
        raise ValueError("Judge returned empty text")
    return {"outputs": outputs, "final": final}


def build_graph():
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(PipelineState)
    graph.add_node("planner", planner)
    graph.add_node("workers", workers)
    graph.add_node("judge", judge)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "workers")
    graph.add_edge("workers", "judge")
    graph.add_edge("judge", END)
    return graph.compile()


def main() -> None:
    parser = argparse.ArgumentParser(description="Local LangGraph multi-agent pipeline")
    parser.add_argument("objective", nargs="?", default="Write a 100-word summary about RAG")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = build_graph().invoke({"objective": args.objective})
    print(result["final"])


if __name__ == "__main__":
    main()

