"""App Pack discovery, validation, and runtime wiring for DocBones.

This module scans ``apps/*/app.yaml``, validates each App Pack against the
contract, imports their ``schemas.py`` dynamically, and returns a registry of
:class:`PackConfig` objects. It also provides helpers to register FastAPI routes,
MCP tools, and Gradio tab entries for each pack.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Runtime models
# ------------------------------------------------------------------


class TaskConfig(BaseModel):
    """Configuration for a single task within an App Pack."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str
    prompt_path: Path
    output_class: type[BaseModel]
    retrieval_k: int
    retrieval_filter: dict[str, Any] | None = None
    python_check_fn: Callable[[BaseModel], None] | None = None


class PackConfig(BaseModel):
    """Runtime configuration for one App Pack."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    display_name: str
    description: str
    disclaimer: str | None = None
    tasks: list[TaskConfig]


# ------------------------------------------------------------------
# Discovery and validation
# ------------------------------------------------------------------


def load_packs(apps_dir: Path | None = None) -> dict[str, PackConfig]:
    """Discover, validate, and load all App Packs under apps_dir.

    Scans ``apps_dir/*/app.yaml``. For each pack:
    - Validates required fields and cross-references.
    - Imports ``schemas.py`` via importlib.
    - Returns a dict keyed by pack name.

    If no packs are found, logs a warning and returns {}.
    If any pack is invalid, logs the error and raises ValueError.

    Args:
        apps_dir: Directory to scan. Defaults to ``apps/`` relative to CWD.

    Returns:
        dict[str, PackConfig] keyed by pack name.

    Raises:
        ValueError: If any App Pack fails validation.
    """
    if apps_dir is None:
        apps_dir = Path.cwd() / "apps"

    yaml_files = sorted(apps_dir.glob("*/app.yaml"))
    if not yaml_files:
        logger.warning("No App Packs found under %s", apps_dir)
        return {}

    packs: dict[str, PackConfig] = {}
    for yaml_path in yaml_files:
        pack = _load_one_pack(yaml_path)
        packs[pack.name] = pack

    return packs


def _load_one_pack(yaml_path: Path) -> PackConfig:
    """Load and validate a single App Pack from its app.yaml path."""
    pack_dir = yaml_path.parent
    pack_name = pack_dir.name

    with yaml_path.open() as f:
        data = yaml.safe_load(f)

    # Required top-level fields
    for field in ("name", "display_name", "description", "tasks"):
        if field not in data:
            raise ValueError(f"App Pack at {yaml_path}: required field {field!r} is missing.")

    if data["name"] != pack_name:
        raise ValueError(
            f"App Pack at {yaml_path}: 'name' field {data['name']!r} "
            f"does not match directory name {pack_name!r}."
        )

    # Import schemas.py
    schemas_module = _import_schemas(pack_dir, pack_name)

    tasks: list[TaskConfig] = []
    for task_data in data["tasks"]:
        tasks.append(_load_task(task_data, pack_dir, yaml_path, schemas_module))

    return PackConfig(
        name=data["name"],
        display_name=data["display_name"],
        description=data["description"],
        disclaimer=data.get("disclaimer"),
        tasks=tasks,
    )


def _import_schemas(pack_dir: Path, pack_name: str) -> Any:
    """Dynamically import the pack's schemas.py via importlib."""
    schemas_path = pack_dir / "schemas.py"
    if not schemas_path.exists():
        raise ValueError(f"schemas.py not found in {pack_dir}")

    module_name = f"apps.{pack_name}.schemas"
    spec = importlib.util.spec_from_file_location(module_name, schemas_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot create module spec for {schemas_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_task(
    task_data: dict[str, Any],
    pack_dir: Path,
    yaml_path: Path,
    schemas_module: Any,
) -> TaskConfig:
    """Validate and construct a TaskConfig from raw task dict."""
    task_id = task_data.get("id")
    if not task_id:
        raise ValueError(f"{yaml_path}: task missing 'id' field.")

    # Prompt file
    prompt_rel = task_data.get("prompt")
    if not prompt_rel:
        raise ValueError(f"{yaml_path} task {task_id!r}: missing 'prompt' field.")
    prompt_path = pack_dir / prompt_rel
    if not prompt_path.exists():
        raise ValueError(f"{yaml_path} task {task_id!r}: prompt file {prompt_path} does not exist.")

    # Output class
    output_class_name = task_data.get("output")
    if not output_class_name:
        raise ValueError(f"{yaml_path} task {task_id!r}: missing 'output' field.")
    output_class = getattr(schemas_module, output_class_name, None)
    if output_class is None:
        raise ValueError(
            f"{yaml_path} task {task_id!r}: class {output_class_name!r} not found in schemas.py."
        )

    # Retrieval config
    retrieval = task_data.get("retrieval", {})
    k = retrieval.get("k")
    if k is None:
        raise ValueError(f"{yaml_path} task {task_id!r}: missing 'retrieval.k' field.")
    if not isinstance(k, int) or not (1 <= k <= 50):
        raise ValueError(
            f"{yaml_path} task {task_id!r}: 'retrieval.k' must be integer 1–50, got {k!r}."
        )

    # Optional python_check
    python_check_fn = None
    if pc_name := task_data.get("python_check"):
        python_check_fn = getattr(schemas_module, pc_name, None)
        if python_check_fn is None:
            raise ValueError(
                f"{yaml_path} task {task_id!r}: python_check {pc_name!r} not found in schemas.py."
            )

    return TaskConfig(
        id=task_id,
        prompt_path=prompt_path,
        output_class=output_class,
        retrieval_k=k,
        retrieval_filter=retrieval.get("filter"),
        python_check_fn=python_check_fn,
    )


# ------------------------------------------------------------------
# Registration helpers
# ------------------------------------------------------------------


def register_routes(
    packs: dict[str, PackConfig],
    app: Any,  # fastapi.FastAPI — typed as Any to avoid circular import
    engine: Any,  # Engine
) -> None:
    """Register POST /{name}/{doc_id}/{task_id} for every task in every pack.

    Args:
        packs: Loaded PackConfig dict from load_packs().
        app: FastAPI application instance.
        engine: Engine instance.
    """
    for pack in packs.values():
        for task in pack.tasks:
            _register_one_route(app, engine, pack, task)


def _register_one_route(app: Any, engine: Any, pack: PackConfig, task: TaskConfig) -> None:
    """Register a single FastAPI route for one pack task."""
    from pydantic import BaseModel as _BaseModel

    pack_name = pack.name
    task_id = task.id
    disclaimer = pack.disclaimer

    class TaskRequest(_BaseModel):
        question: str | None = None

    async def task_handler(doc_id: str, body: TaskRequest) -> dict:
        from fastapi import HTTPException

        try:
            result = engine.run_task(pack_name, task_id, doc_id, body.question)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        output = result.model_dump()
        if disclaimer:
            output["disclaimer"] = disclaimer
        return output

    # Build route path and register
    route_path = f"/{pack_name}/{{doc_id}}/{task_id}"
    app.add_api_route(
        route_path,
        task_handler,
        methods=["POST"],
        name=f"{pack_name}_{task_id}",
        tags=[pack.display_name],
    )


def register_mcp_tools(
    packs: dict[str, PackConfig],
    mcp: Any,  # FastMCP instance
    engine: Any,
) -> None:
    """Register MCP tool {name}_{task_id} for every task in every pack."""
    for pack in packs.values():
        for task in pack.tasks:
            _register_mcp_tool(mcp, engine, pack, task)


def _register_mcp_tool(mcp: Any, engine: Any, pack: PackConfig, task: TaskConfig) -> None:
    """Register a single MCP tool for one pack task."""
    tool_name = f"{pack.name}_{task.id}"
    description = f"{pack.display_name} — {task.id}"

    def tool_fn(doc_id: str, question: str | None = None) -> dict:
        result = engine.run_task(pack.name, task.id, doc_id, question)
        output = result.model_dump()
        if pack.disclaimer:
            output["disclaimer"] = pack.disclaimer
        return output

    tool_fn.__name__ = tool_name
    tool_fn.__doc__ = description
    mcp.tool(name=tool_name, description=description)(tool_fn)


def register_gradio_tabs(
    packs: dict[str, PackConfig],
    engine: Any,
) -> list:
    """Return a list of (pack_name, display_name, tasks) tuples for Gradio wiring.

    Returns:
        List of (pack_name, display_name, list[task_id]) tuples.
        The Gradio UI consumes this to build tabs.
    """
    return [(pack.name, pack.display_name, [t.id for t in pack.tasks]) for pack in packs.values()]
