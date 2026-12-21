"""A guarded local-Qwen browser agent built on Playwright."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from urllib.parse import quote_plus

import requests
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from playwright.sync_api import Page


OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen3-local:latest")
MAX_STEPS = 15
TIMEOUT_SECONDS = 60


class BrowserTools:
    def __init__(self, page: Page) -> None:
        self.page = page

    def search_web(self, query: str) -> str:
        self.page.goto(f"https://www.google.com/search?q={quote_plus(query)}", wait_until="domcontentloaded")
        return self.read_page()

    def click(self, selector: str) -> str:
        self.page.locator(selector).first.click(timeout=8_000)
        self.page.wait_for_load_state("domcontentloaded")
        return self.read_page()

    def type_text(self, selector: str, text: str) -> str:
        self.page.locator(selector).first.fill(text, timeout=8_000)
        return f"Typed into {selector}"

    def read_page(self) -> str:
        return self.page.locator("body").inner_text(timeout=8_000)[:12_000]


def plan_action(goal: str, observation: str, history: list[dict]) -> dict:
    prompt = f"""You control a browser to achieve the goal. Choose exactly one next action.
Available actions:
- search_web with argument query
- click with argument selector (use a visible text selector such as text=Unit 1 when useful)
- type_text with arguments selector and text
- read_page with no arguments
- done when the goal is complete
Return only JSON, for example {{"action":"search_web","query":"...","reason":"..."}}.
Goal: {goal}
Recent history: {json.dumps(history[-3:], ensure_ascii=False)}
Current page text: {observation[:6000]}"""
    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={"model": QWEN_MODEL, "prompt": prompt, "format": "json", "stream": False},
        timeout=30,
    )
    response.raise_for_status()
    return json.loads(response.json()["response"])


def execute_action(tools: BrowserTools, action: dict) -> str:
    name = action.get("action")
    if name == "search_web":
        return tools.search_web(action["query"])
    if name == "click":
        return tools.click(action["selector"])
    if name == "type_text":
        return tools.type_text(action["selector"], action["text"])
    if name == "read_page":
        return tools.read_page()
    if name == "done":
        return "Goal complete"
    raise ValueError(f"Unknown action: {name}")


def run_agent(
    goal: str,
    screenshot_dir: Path = Path("browser/screenshots"),
    max_steps: int = MAX_STEPS,
    timeout_seconds: int = TIMEOUT_SECONDS,
) -> list[dict]:
    from playwright.sync_api import sync_playwright

    screenshot_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    history: list[dict] = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.set_default_timeout(8_000)
        tools = BrowserTools(page)
        observation = "Browser is open on a blank page."
        try:
            for step in range(1, max_steps + 1):
                if time.monotonic() - started >= timeout_seconds:
                    raise TimeoutError(f"Agent exceeded {timeout_seconds}s timeout")
                action = plan_action(goal, observation, history)
                try:
                    observation = execute_action(tools, action)
                except Exception as exc:
                    observation = f"Tool error: {type(exc).__name__}: {exc}"
                history.append({"step": step, "action": action, "observation": observation[:1000]})
                page.screenshot(path=str(screenshot_dir / f"step_{step:02d}.png"), full_page=True)
                if action.get("action") == "done":
                    return history
            raise RuntimeError(f"Goal not completed within {max_steps} steps")
        finally:
            browser.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Local-Qwen Playwright browser agent")
    parser.add_argument("goal", nargs="?", default="Find 'free agents course' and open unit 1")
    args = parser.parse_args()
    history = run_agent(args.goal)
    print(json.dumps(history, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

