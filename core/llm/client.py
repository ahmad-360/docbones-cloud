"""LLM client — single entry point for all LLM calls in DocBones.

Backend is selected once at module import time via ``_select_backend()``.
Never call Ollama or Bedrock SDKs outside this file.
"""

from __future__ import annotations

import json
import os
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ValidationError

# ------------------------------------------------------------------
# Backend protocol
# ------------------------------------------------------------------


@runtime_checkable
class LLMBackend(Protocol):
    """Protocol satisfied by BedrockBackend and OllamaBackend."""

    def complete(self, prompt: str) -> str:
        """Return plain-text completion for prompt."""
        ...


# ------------------------------------------------------------------
# Ollama backend
# ------------------------------------------------------------------


class OllamaBackend:
    """Ollama local LLM backend.

    Reads OLLAMA_MODEL_ID (default: llama3.1) and OLLAMA_BASE_URL
    (default: http://localhost:11434) from environment variables.
    """

    def __init__(self) -> None:
        self._model = os.environ.get("OLLAMA_MODEL_ID", "llama3.1")
        self._host = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

    def complete(self, prompt: str) -> str:
        """Call Ollama chat API and return the assistant message content.

        Args:
            prompt: The prompt to send to the model.

        Returns:
            Plain-text response string.

        Raises:
            RuntimeError: Wrapping any Ollama SDK or network exception.
        """
        try:
            import ollama

            client = ollama.Client(host=self._host)
            response = client.chat(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
            )
            return response["message"]["content"]
        except Exception as exc:
            raise RuntimeError(f"Ollama backend ({self._model}) failed: {exc}") from exc


# ------------------------------------------------------------------
# Bedrock backend
# ------------------------------------------------------------------


class BedrockBackend:
    """Amazon Bedrock (Claude) backend.

    Reads BEDROCK_MODEL_ID from environment variables.
    AWS credentials are read from standard AWS env vars / IAM role.
    """

    def __init__(self) -> None:
        self._model_id = os.environ.get(
            "BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20241022-v2:0"
        )

    def complete(self, prompt: str) -> str:
        """Call Bedrock converse API and return the assistant message content.

        Args:
            prompt: The prompt to send to the model.

        Returns:
            Plain-text response string.

        Raises:
            RuntimeError: Wrapping any boto3 or network exception.
        """
        try:
            import boto3

            client = boto3.client("bedrock-runtime")
            response = client.converse(
                modelId=self._model_id,
                messages=[{"role": "user", "content": [{"text": prompt}]}],
            )
            return response["output"]["message"]["content"][0]["text"]
        except Exception as exc:
            raise RuntimeError(f"Bedrock backend ({self._model_id}) failed: {exc}") from exc


# ------------------------------------------------------------------
# Backend selection (once at import)
# ------------------------------------------------------------------


def _select_backend() -> LLMBackend:
    """Select backend based on LLM_BACKEND env var.

    Returns OllamaBackend if LLM_BACKEND=='ollama', else BedrockBackend.
    """
    if os.environ.get("LLM_BACKEND", "").lower() == "ollama":
        return OllamaBackend()
    return BedrockBackend()


_backend: LLMBackend = _select_backend()


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------


def complete(prompt: str) -> str:
    """Return plain-text completion using the active backend.

    Args:
        prompt: The prompt to send to the LLM.

    Returns:
        Plain-text response string.

    Raises:
        RuntimeError: If the backend raises any exception.
    """
    return _backend.complete(prompt)


def complete_json(prompt: str, schema: type[BaseModel]) -> BaseModel:
    """Return a schema-validated Pydantic model from a JSON completion.

    Sends the prompt to the LLM and validates the JSON response against
    ``schema``. On validation failure, sends a correction prompt with the
    error message and retries once. Raises ``ValueError`` if the retry
    also fails.

    Args:
        prompt: The prompt requesting a JSON response.
        schema: Pydantic v2 model class to validate against.

    Returns:
        A validated instance of ``schema``.

    Raises:
        ValueError: If both attempts fail Pydantic validation.
        RuntimeError: If the backend raises a hard error.
    """
    response = _backend.complete(prompt)
    model, error = _try_parse(response, schema)
    if model is not None:
        return model

    # Retry with correction prompt
    correction_prompt = (
        f"{prompt}\n\n"
        f"Your previous response was not valid JSON matching the required schema.\n"
        f"Validation error: {error}\n"
        f"Please respond with ONLY a valid JSON object matching the schema. "
        f"No explanation, no markdown, just the JSON."
    )
    retry_response = _backend.complete(correction_prompt)
    model, error = _try_parse(retry_response, schema)
    if model is not None:
        return model
    raise ValueError(f"complete_json failed after retry: {error}")


def _try_parse(response: str, schema: type[BaseModel]) -> tuple[BaseModel | None, str | None]:
    """Attempt to parse response as JSON and validate against schema.

    Args:
        response: Raw string from the LLM.
        schema: Pydantic v2 model class to validate against.

    Returns:
        (model, None) on success, (None, error_message) on failure.
    """
    # Strip markdown code fences if present
    text = response.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    text = text.strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"JSON decode error: {exc}"

    try:
        return schema.model_validate(data), None
    except ValidationError as exc:
        return None, str(exc)
