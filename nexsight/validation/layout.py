"""Validate that the NexSight source tree remains portable and self-consistent."""

from __future__ import annotations

import ast
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from nexsight.paths import BENCHMARK_ROOT, CONFIG_ROOT, PROJECT_ROOT

RESOURCE_KEYS = {"config_path", "system_prompt", "yaml_path"}
LOCAL_REFERENCE_KEYS = {"binding", "import"}
FORBIDDEN_STABLE_TEXT = ("/gpfs/" + "users/", "/gpfs/" + "shared_data/", "10." + "233.")
SECRET_PATTERN = re.compile(r"sk-[A-Za-z0-9_-]{24,}")


def _module_file(module: str) -> Path:
    base = PROJECT_ROOT.joinpath(*module.split("."))
    module_file = base.with_suffix(".py")
    return module_file if module_file.exists() else base / "__init__.py"


@lru_cache(maxsize=None)
def _defined_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    node_types = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    return {node.name for node in tree.body if isinstance(node, node_types)}


def _walk_config(value: Any, source: Path, errors: list[str], counts: dict[str, int]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            is_resource_path = child.endswith((".md", ".yaml", ".yml")) if isinstance(child, str) else False
            if key in RESOURCE_KEYS and is_resource_path and not child.startswith("${"):
                counts["resource_refs"] += 1
                target = (source.parent / child).resolve()
                if not target.exists():
                    errors.append(f"{source}: missing {key} target {child}")

            if key in LOCAL_REFERENCE_KEYS and isinstance(child, str) and child.startswith("nexsight."):
                counts["local_bindings"] += 1
                module, separator, attribute = child.partition(":")
                target = _module_file(module)
                if not target.exists():
                    errors.append(f"{source}: missing local module for {child}")
                elif separator and attribute not in _defined_names(target):
                    errors.append(f"{source}: missing local attribute for {child}")

            _walk_config(child, source, errors, counts)
    elif isinstance(value, list):
        for child in value:
            _walk_config(child, source, errors, counts)


def _validate_configs(errors: list[str], counts: dict[str, int]) -> None:
    for path in CONFIG_ROOT.rglob("*.yaml"):
        counts["configs"] += 1
        try:
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            _walk_config(config, path, errors, counts)
        except Exception as exc:
            errors.append(f"{path}: invalid YAML: {exc}")


def _validate_manifests(errors: list[str], counts: dict[str, int]) -> None:
    manifest_root = BENCHMARK_ROOT / "manifests"
    for path in manifest_root.rglob("*.jsonl"):
        counts["manifests"] += 1
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            counts["manifest_records"] += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path}:{line_number}: invalid JSON: {exc}")
                continue
            for key in ("video", "video_path"):
                value = record.get(key)
                if isinstance(value, str) and (Path(value).is_absolute() or value.startswith("/gpfs")):
                    errors.append(f"{path}:{line_number}: {key} must be portable, got {value}")


def _nested_value(record: dict[str, Any], dotted_key: str) -> Any:
    value: Any = record
    for key in dotted_key.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _validate_benchmark_configs(errors: list[str], counts: dict[str, int]) -> None:
    config_root = CONFIG_ROOT / "benchmarks"
    if not config_root.exists():
        return
    for path in config_root.glob("*.yaml"):
        counts["benchmark_configs"] += 1
        try:
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{path}: invalid benchmark YAML: {exc}")
            continue
        if not isinstance(config, dict):
            errors.append(f"{path}: benchmark config must be an object")
            continue

        dataset = config.get("dataset")
        if not isinstance(dataset, dict) or not isinstance(dataset.get("manifest"), str):
            errors.append(f"{path}: dataset.manifest is required")
            continue
        manifest = (PROJECT_ROOT / dataset["manifest"]).resolve()
        if not manifest.is_file():
            errors.append(f"{path}: missing dataset manifest {dataset['manifest']}")
            continue
        try:
            records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        except Exception as exc:
            errors.append(f"{path}: cannot read dataset manifest: {exc}")
            continue

        expected = dataset.get("expected") if isinstance(dataset.get("expected"), dict) else {}
        expected_questions = expected.get("questions")
        if isinstance(expected_questions, int) and len(records) != expected_questions:
            errors.append(f"{path}: expected {expected_questions} questions, found {len(records)}")
        video_counts: dict[str, int] = {}
        for record in records:
            video = str(record.get("video", ""))
            video_counts[video] = video_counts.get(video, 0) + 1
        expected_videos = expected.get("videos")
        if isinstance(expected_videos, int) and len(video_counts) != expected_videos:
            errors.append(f"{path}: expected {expected_videos} videos, found {len(video_counts)}")
        questions_per_video = expected.get("questions_per_video")
        if isinstance(questions_per_video, int) and any(count != questions_per_video for count in video_counts.values()):
            errors.append(f"{path}: not every video has {questions_per_video} questions")

        selection = dataset.get("selection") if isinstance(dataset.get("selection"), dict) else {}
        for dotted_key, expected_value in selection.items():
            if any(_nested_value(record, str(dotted_key)) != expected_value for record in records):
                errors.append(f"{path}: manifest violates selection {dotted_key}={expected_value}")

        task = config.get("task") if isinstance(config.get("task"), dict) else {}
        expected_kind = task.get("answer_spec_kind")
        if isinstance(expected_kind, str) and any(
            _nested_value(record, "answer_spec.kind") != expected_kind for record in records
        ):
            errors.append(f"{path}: manifest answer_spec.kind must be {expected_kind}")


def _validate_stable_text(errors: list[str], counts: dict[str, int]) -> None:
    roots = (PROJECT_ROOT / "nexsight", CONFIG_ROOT, PROJECT_ROOT / "services")
    for root in roots:
        for path in root.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            counts["stable_files"] += 1
            for forbidden in FORBIDDEN_STABLE_TEXT:
                if forbidden in text:
                    errors.append(f"{path}: contains non-portable text {forbidden!r}")
            if SECRET_PATTERN.search(text):
                errors.append(f"{path}: contains a secret-like API key")


def main() -> int:
    counts = {
        "configs": 0,
        "benchmark_configs": 0,
        "resource_refs": 0,
        "local_bindings": 0,
        "manifests": 0,
        "manifest_records": 0,
        "stable_files": 0,
    }
    errors: list[str] = []
    _validate_configs(errors, counts)
    _validate_manifests(errors, counts)
    _validate_benchmark_configs(errors, counts)
    _validate_stable_text(errors, counts)

    summary = " ".join(f"{key}={value}" for key, value in counts.items())
    print(f"NexSight layout: {summary} errors={len(errors)}")
    for error in errors:
        print(f"ERROR: {error}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
