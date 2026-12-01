"""Unit tests for core/packs.py pack loader."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from core.packs import load_packs


def write_pack(
    tmp_path: Path,
    name: str,
    yaml_content: str,
    schema_code: str,
    prompts: dict[str, str],
) -> Path:
    """Helper: create a minimal valid app pack in tmp_path/name/."""
    pack_dir = tmp_path / "apps" / name
    pack_dir.mkdir(parents=True)
    (pack_dir / "app.yaml").write_text(yaml_content, encoding="utf-8")
    (pack_dir / "schemas.py").write_text(schema_code, encoding="utf-8")
    prompts_dir = pack_dir / "prompts"
    prompts_dir.mkdir()
    for fname, content in prompts.items():
        (prompts_dir / fname).write_text(content, encoding="utf-8")
    return pack_dir


MINIMAL_SCHEMA = textwrap.dedent("""
    from pydantic import BaseModel
    class MyOutput(BaseModel):
        result: str
        source_page: int
""")

MINIMAL_YAML = textwrap.dedent("""
    name: mypck
    display_name: "My Pack"
    description: "A test pack."
    tasks:
      - id: mytask
        prompt: prompts/mytask.md
        output: MyOutput
        retrieval:
          k: 5
""")

MINIMAL_PROMPT = "Context: {context}\nQuestion: {question}\nReturn JSON."


class TestLoadPacksSuccess:
    def test_loads_valid_pack(self, tmp_path: Path) -> None:
        write_pack(tmp_path, "mypck", MINIMAL_YAML, MINIMAL_SCHEMA, {"mytask.md": MINIMAL_PROMPT})
        packs = load_packs(tmp_path / "apps")
        assert "mypck" in packs
        assert packs["mypck"].display_name == "My Pack"

    def test_task_config_populated(self, tmp_path: Path) -> None:
        write_pack(tmp_path, "mypck", MINIMAL_YAML, MINIMAL_SCHEMA, {"mytask.md": MINIMAL_PROMPT})
        packs = load_packs(tmp_path / "apps")
        task = packs["mypck"].tasks[0]
        assert task.id == "mytask"
        assert task.retrieval_k == 5
        assert task.output_class.__name__ == "MyOutput"

    def test_no_packs_returns_empty_dict(self, tmp_path: Path) -> None:
        apps_dir = tmp_path / "apps"
        apps_dir.mkdir()
        packs = load_packs(apps_dir)
        assert packs == {}

    def test_disclaimer_loaded(self, tmp_path: Path) -> None:
        yaml_with_disclaimer = MINIMAL_YAML + '\ndisclaimer: "Test disclaimer."'
        write_pack(
            tmp_path, "mypck", yaml_with_disclaimer, MINIMAL_SCHEMA, {"mytask.md": MINIMAL_PROMPT}
        )
        packs = load_packs(tmp_path / "apps")
        assert packs["mypck"].disclaimer == "Test disclaimer."


class TestLoadPacksValidation:
    def test_missing_required_field_raises(self, tmp_path: Path) -> None:
        bad_yaml = "display_name: X\ndescription: Y\ntasks: []\n"  # name missing
        write_pack(tmp_path, "mypck", bad_yaml, MINIMAL_SCHEMA, {})
        with pytest.raises(ValueError, match="name"):
            load_packs(tmp_path / "apps")

    def test_name_mismatch_raises(self, tmp_path: Path) -> None:
        bad_yaml = "name: wrong\ndisplay_name: X\ndescription: Y\ntasks: []\n"
        write_pack(tmp_path, "mypck", bad_yaml, MINIMAL_SCHEMA, {})
        with pytest.raises(ValueError, match="wrong"):
            load_packs(tmp_path / "apps")

    def test_missing_prompt_file_raises(self, tmp_path: Path) -> None:
        write_pack(tmp_path, "mypck", MINIMAL_YAML, MINIMAL_SCHEMA, {})  # no prompt file
        with pytest.raises(ValueError, match="does not exist"):
            load_packs(tmp_path / "apps")

    def test_missing_output_class_raises(self, tmp_path: Path) -> None:
        bad_yaml = MINIMAL_YAML.replace("MyOutput", "NonExistentClass")
        write_pack(tmp_path, "mypck", bad_yaml, MINIMAL_SCHEMA, {"mytask.md": MINIMAL_PROMPT})
        with pytest.raises(ValueError, match="NonExistentClass"):
            load_packs(tmp_path / "apps")

    def test_invalid_k_raises(self, tmp_path: Path) -> None:
        bad_yaml = MINIMAL_YAML.replace("k: 5", "k: 999")
        write_pack(tmp_path, "mypck", bad_yaml, MINIMAL_SCHEMA, {"mytask.md": MINIMAL_PROMPT})
        with pytest.raises(ValueError, match="1.50"):
            load_packs(tmp_path / "apps")

    def test_missing_python_check_fn_raises(self, tmp_path: Path) -> None:
        yaml_with_check = textwrap.dedent("""
            name: mypck
            display_name: "My Pack"
            description: "A test pack."
            tasks:
              - id: mytask
                prompt: prompts/mytask.md
                output: MyOutput
                retrieval:
                  k: 5
                python_check: nonexistent_fn
        """)
        write_pack(
            tmp_path, "mypck", yaml_with_check, MINIMAL_SCHEMA, {"mytask.md": MINIMAL_PROMPT}
        )
        with pytest.raises(ValueError, match="nonexistent_fn"):
            load_packs(tmp_path / "apps")
