"""Unit tests for core/llm/client.py — always mock the backend."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel


class SimpleSchema(BaseModel):
    name: str
    value: int


def set_backend(mock_backend):
    """Replace the module-level _backend with a mock."""
    import core.llm.client as llm

    llm._backend = mock_backend


@pytest.fixture(autouse=True)
def restore_backend():
    """Restore _backend after each test."""
    import core.llm.client as llm

    original = llm._backend
    yield
    llm._backend = original


class TestComplete:
    def test_returns_backend_response(self):
        mock_backend = MagicMock()
        mock_backend.complete.return_value = "Hello from LLM"
        set_backend(mock_backend)
        from core.llm.client import complete

        assert complete("say hello") == "Hello from LLM"

    def test_propagates_runtime_error(self):
        mock_backend = MagicMock()
        mock_backend.complete.side_effect = RuntimeError("network down")
        set_backend(mock_backend)
        from core.llm.client import complete

        with pytest.raises(RuntimeError, match="network down"):
            complete("prompt")


class TestCompleteJson:
    def test_valid_json_returned_on_first_attempt(self):
        mock_backend = MagicMock()
        mock_backend.complete.return_value = '{"name": "Alice", "value": 42}'
        set_backend(mock_backend)
        from core.llm.client import complete_json

        result = complete_json("give me json", SimpleSchema)
        assert result.name == "Alice"
        assert result.value == 42
        mock_backend.complete.assert_called_once()

    def test_retries_on_invalid_json(self):
        mock_backend = MagicMock()
        mock_backend.complete.side_effect = [
            "not json at all",
            '{"name": "Bob", "value": 7}',
        ]
        set_backend(mock_backend)
        from core.llm.client import complete_json

        result = complete_json("give me json", SimpleSchema)
        assert result.name == "Bob"
        assert mock_backend.complete.call_count == 2

    def test_retries_on_validation_failure(self):
        mock_backend = MagicMock()
        mock_backend.complete.side_effect = [
            '{"name": "X"}',  # missing 'value' — validation fails
            '{"name": "X", "value": 1}',
        ]
        set_backend(mock_backend)
        from core.llm.client import complete_json

        result = complete_json("give me json", SimpleSchema)
        assert result.value == 1
        assert mock_backend.complete.call_count == 2

    def test_raises_value_error_after_two_failures(self):
        mock_backend = MagicMock()
        mock_backend.complete.return_value = "still not json"
        set_backend(mock_backend)
        from core.llm.client import complete_json

        with pytest.raises(ValueError, match="complete_json failed after retry"):
            complete_json("give me json", SimpleSchema)
        assert mock_backend.complete.call_count == 2

    def test_strips_markdown_code_fences(self):
        mock_backend = MagicMock()
        mock_backend.complete.return_value = '```json\n{"name": "Carol", "value": 9}\n```'
        set_backend(mock_backend)
        from core.llm.client import complete_json

        result = complete_json("give me json", SimpleSchema)
        assert result.name == "Carol"

    def test_correction_prompt_includes_error(self):
        mock_backend = MagicMock()
        mock_backend.complete.side_effect = [
            "bad",
            '{"name": "D", "value": 5}',
        ]
        set_backend(mock_backend)
        from core.llm.client import complete_json

        complete_json("original prompt", SimpleSchema)
        second_call_prompt = mock_backend.complete.call_args_list[1][0][0]
        assert "Validation error" in second_call_prompt or "JSON decode error" in second_call_prompt

    def test_import_boundary_no_other_file_calls_bedrock_or_ollama(self):
        """No module outside core/llm/client.py imports boto3 or ollama directly."""
        import ast
        from pathlib import Path

        disallowed = {"boto3", "ollama"}
        violations = []
        for py_file in Path("core").rglob("*.py"):
            if py_file == Path("core/llm/client.py"):
                continue
            source = py_file.read_text(encoding="utf-8")
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name in disallowed:
                            violations.append((str(py_file), alias.name))
                elif isinstance(node, ast.ImportFrom):
                    if node.module and any(node.module.startswith(d) for d in disallowed):
                        violations.append((str(py_file), node.module))
        assert violations == [], f"Disallowed direct imports: {violations}"
