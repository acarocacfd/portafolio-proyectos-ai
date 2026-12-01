"""Small Ollama REST client with explicit timeouts."""

from __future__ import annotations

import json
import re
from typing import Any

import requests


class OllamaClient:
    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    def generate(
        self,
        prompt: str,
        *,
        json_mode: bool = False,
        temperature: float = 0.1,
        timeout: int = 180,
        max_tokens: int = 512,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if json_mode:
            payload["format"] = "json"
        response = requests.post(
            f"{self.base_url}/api/generate", json=payload, timeout=timeout
        )
        response.raise_for_status()
        return clean_model_output(response.json()["response"])

    def rewrite_query(self, query: str, history: list[dict]) -> str:
        """Resolve pronouns from recent chat without inventing new concepts."""
        if not history:
            return query
        prompt = f"""Rewrite the last question as a standalone document-search query.
Preserve the user's language and intent. Do not answer it or add facts.
Return JSON only: {{"query":"..."}}
Recent conversation: {json.dumps(history[-4:], ensure_ascii=False)}
Question: {query}"""
        try:
            value = json.loads(
                self.generate(prompt, json_mode=True, timeout=60, max_tokens=80)
            )
            return str(value.get("query") or query).strip()
        except (requests.RequestException, ValueError, TypeError, json.JSONDecodeError):
            return query


def clean_model_output(text: str) -> str:
    """Remove reasoning-channel artifacts emitted by some local model templates."""
    text = text.strip()
    final = re.search(
        r"<\|?channel\|?>\s*final(?:\s*<\|?message\|?>)?", text, flags=re.IGNORECASE
    )
    if final:
        return text[final.end() :].strip()
    channels = list(re.finditer(r"<\|?channel\|?>", text, flags=re.IGNORECASE))
    if len(channels) > 1:
        return text[channels[-1].end() :].strip()
    return text

