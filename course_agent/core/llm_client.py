"""Minimal OpenAI Chat Completions compatible HTTP client."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from course_agent.core.telemetry import model_request, model_usage


class LLMError(RuntimeError):
    """Raised when the model service cannot return a usable response."""

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


class LLMClient:
    def __init__(self, api_key: str, base_url: str, model: str, timeout: int = 45):
        if not api_key:
            raise ValueError("LLM_API_KEY is empty; configure it in your .env file.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        model_request()
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0.2,
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise LLMError(f"Model request failed: HTTP {exc.code}",
                           retryable=exc.code in {408, 429, 500, 502, 503, 504}) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise LLMError(f"Model connection failed: {exc}", retryable=True) from exc
        except json.JSONDecodeError as exc:
            raise LLMError("Model response was not valid JSON.") from exc

        model_usage(body.get("usage"))
        try:
            return body["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("Model response did not contain a chat message.") from exc
