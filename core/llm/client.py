"""LLM client. The only module allowed to call an LLM API.

Backend: Google Gemini (``generateContent`` REST endpoint).
Model id from ``GEMINI_MODEL``, API key from ``GEMINI_API_KEY``.

All credentials come from environment variables only — never hard-coded.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from core.exceptions import LLMOutputError

T = TypeVar("T", bound=BaseModel)

DEFAULT_GEMINI_MODEL = "gemini-2.0-flash-lite"
DEFAULT_TIMEOUT_S = 120.0
MAX_TOKENS = 4096
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)

GEMINI_BASE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)


class GeminiBackend:
    """Google Gemini REST backend (``generateContent``).

    Reads ``GEMINI_API_KEY`` and ``GEMINI_MODEL`` from the environment.

    Args:
        api_key: Override env var ``GEMINI_API_KEY``.
        model_id: Override env var ``GEMINI_MODEL``.
    """

    name = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        model_id: str | None = None,
    ) -> None:
        self.api_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        self.model_id = (
            model_id or os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        ).strip()
        self.timeout = float(os.environ.get("LLM_TIMEOUT_S", DEFAULT_TIMEOUT_S))
        if not self.api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. "
                "Export it as an environment variable before starting DocBones."
            )

    def complete(self, prompt: str, json_schema: dict[str, Any] | None = None) -> str:
        """Call Gemini generateContent and return the text completion.

        Retries up to three times on 429 / 503 responses.

        Args:
            prompt: The full prompt string.
            json_schema: When given, instructs Gemini to reply with
                ``application/json``.

        Returns:
            The model's text response.

        Raises:
            RuntimeError: On API error or exhausted retries.
        """
        url = GEMINI_BASE_URL.format(model=self.model_id)
        generation_config: dict[str, Any] = {
            "temperature": 0.0,
            "maxOutputTokens": MAX_TOKENS,
        }
        if json_schema is not None:
            generation_config["responseMimeType"] = "application/json"

        body: dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": generation_config,
        }
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

        for attempt in range(3):
            try:
                response = httpx.post(
                    url,
                    json=body,
                    headers=headers,
                    timeout=self.timeout,
                )
                if response.status_code in (429, 503) and attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                response.raise_for_status()
                data = response.json()
                candidates = data.get("candidates") or []
                if not candidates:
                    raise RuntimeError("Gemini: response contained no candidates")
                parts = candidates[0].get("content", {}).get("parts") or []
                return "".join(part.get("text", "") for part in parts)
            except httpx.HTTPStatusError as exc:
                raise RuntimeError(
                    f"Gemini: HTTP {exc.response.status_code}: {exc.response.text[:300]}"
                ) from exc
            except RuntimeError:
                raise
            except Exception as exc:
                raise RuntimeError(f"Gemini: {exc}") from exc

        raise RuntimeError("Gemini: exceeded retry attempts")


def extract_json(text: str) -> str:
    """Pull the JSON object out of a completion (strips code fences and surrounding text).

    Args:
        text: Raw model output.

    Returns:
        A string starting with ``{`` and ending with ``}``.

    Raises:
        ValueError: If no JSON object can be found.
    """
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object found in the model response")
    return text[start : end + 1]


class LLMClient:
    """Plain and schema-validated completions on top of GeminiBackend.

    Args:
        backend: Inject a custom backend (defaults to a fresh ``GeminiBackend()``).
    """

    def __init__(self, backend: GeminiBackend | None = None) -> None:
        self._backend = backend

    @property
    def backend(self) -> GeminiBackend:
        """The active backend, created lazily on first use."""
        if self._backend is None:
            self._backend = GeminiBackend()
        return self._backend

    def complete(self, prompt: str) -> str:
        """Return a plain-text completion.

        Args:
            prompt: Prompt string.

        Returns:
            Model response text.
        """
        return self.backend.complete(prompt)

    def complete_json(self, prompt: str, schema: type[T]) -> T:
        """Return a completion validated against schema, with one corrective retry.

        Args:
            prompt: Prompt string.
            schema: Pydantic model class to validate against.

        Returns:
            Validated model instance.

        Raises:
            LLMOutputError: If both attempts fail validation.
        """
        json_schema = schema.model_json_schema()
        full_prompt = (
            f"{prompt}\n\nReturn only one JSON object matching this JSON schema:\n"
            f"{json.dumps(json_schema)}"
        )
        raw = self.backend.complete(full_prompt, json_schema)
        try:
            return self._validate(raw, schema)
        except (ValueError, ValidationError) as first_error:
            retry = (
                f"{full_prompt}\n\nYour previous answer was invalid:\n{raw[:2000]}\n\n"
                f"Error: {first_error}\nReturn a corrected JSON object only."
            )
            raw = self.backend.complete(retry, json_schema)
            try:
                return self._validate(raw, schema)
            except (ValueError, ValidationError) as second_error:
                raise LLMOutputError(
                    f"LLM output failed validation twice: {second_error}"
                ) from second_error

    @staticmethod
    def _validate(raw: str, schema: type[T]) -> T:
        """Parse and validate raw model output against schema.

        Args:
            raw: Raw model output string.
            schema: Pydantic model class.

        Returns:
            Validated model instance.
        """
        return schema.model_validate_json(extract_json(raw))


_default_client = LLMClient()


def complete(prompt: str) -> str:
    """Module-level shortcut using the default client.

    Args:
        prompt: Prompt string.
    """
    return _default_client.complete(prompt)


def complete_json(prompt: str, schema: type[T]) -> T:
    """Module-level shortcut using the default client.

    Args:
        prompt: Prompt string.
        schema: Pydantic model class.
    """
    return _default_client.complete_json(prompt, schema)
