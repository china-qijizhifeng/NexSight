"""Small, dependency-free helpers for replayable and compact agent traces.

Trace persistence must never contain inline image bytes.  Video/image tools are
responsible for writing frames to ``artifact_root``; this module only records
their paths and hashes.  In particular, inline base64 is *not* decoded here.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import unquote, urlparse


DATA_IMAGE_RE = re.compile(
    r"data:image/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=_-]+",
    re.IGNORECASE,
)
BASE64_KEYS = {
    "base64",
    "b64",
    "image_base64",
    "image_b64",
    "image_bytes",
    "bytes",
}
PATH_KEYS = (
    "path",
    "image_path",
    "output_path",
    "source_image_path",
    "file_path",
    "url",
    "image_url",
)


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool, list, tuple, dict)):
        return value
    for attr in ("model_dump", "dict", "to_dict"):
        fn = getattr(value, attr, None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                pass
    value_dict = getattr(value, "__dict__", None)
    if isinstance(value_dict, dict):
        return {k: v for k, v in value_dict.items() if not str(k).startswith("_")}
    return str(value)


def _is_inline_image(value: Any) -> bool:
    return isinstance(value, str) and value.lstrip().lower().startswith("data:image/")


def _path_from_source(source: str) -> Path | None:
    value = source.strip()
    if not value or _is_inline_image(value):
        return None
    parsed = urlparse(value)
    if parsed.scheme == "file":
        return Path(unquote(parsed.path))
    if parsed.scheme and parsed.scheme not in {"file"}:
        return None
    return Path(value)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def make_image_ref(
    source: str | None,
    *,
    artifact_root: str | Path | None = None,
    mime_type: str | None = None,
    detail: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an image reference without decoding or copying image bytes."""
    root = Path(artifact_root).expanduser().resolve() if artifact_root else None
    path = _path_from_source(source) if isinstance(source, str) else None
    resolved: Path | None = None
    stored_path: str | None = None
    status = "not_persisted"
    digest: str | None = None
    outside_root = False

    if path is not None:
        resolved = path.expanduser()
        if not resolved.is_absolute() and root is not None:
            resolved = root / resolved
        resolved = resolved.resolve()
        if root is not None:
            try:
                stored_path = resolved.relative_to(root).as_posix()
            except ValueError:
                stored_path = str(resolved)
                outside_root = True
        else:
            stored_path = str(resolved)

        if resolved.is_file():
            status = "external" if outside_root else "available"
            digest = sha256_file(resolved)
        else:
            status = "missing"

    ref: dict[str, Any] = {
        "type": "image_ref",
        "artifact_id": f"sha256:{digest}" if digest else None,
        "path": stored_path,
        "sha256": digest,
        "status": status,
    }
    if mime_type:
        ref["mime_type"] = mime_type
    if detail:
        ref["detail"] = detail
    if metadata:
        for key, value in metadata.items():
            if key not in ref and value is not None:
                ref[key] = sanitize_trace_payload(value, artifact_root=root)
    return ref


def _mapping_image_source(value: dict[str, Any]) -> str | None:
    for key in PATH_KEYS:
        candidate = value.get(key)
        if isinstance(candidate, str) and candidate.strip():
            return candidate
    return None


def sanitize_trace_payload(
    value: Any,
    *,
    artifact_root: str | Path | None = None,
) -> Any:
    """Recursively remove inline image bytes while preserving ``image_ref``.

    Image dictionaries containing an existing path become ``image_ref``.  An
    inline-only image becomes a ``not_persisted`` reference, deliberately
    without attempting to decode it.
    """
    value = _jsonable(value)

    if isinstance(value, bytes):
        return "[binary removed from trace]"
    if isinstance(value, str):
        if _is_inline_image(value):
            mime = value.split(";", 1)[0][len("data:") :] or "image/jpeg"
            return make_image_ref(None, artifact_root=artifact_root, mime_type=mime)
        if "data:image/" in value.lower():
            return DATA_IMAGE_RE.sub("[inline image removed from trace]", value)
        return value
    if isinstance(value, (list, tuple)):
        return [sanitize_trace_payload(item, artifact_root=artifact_root) for item in value]
    if not isinstance(value, dict):
        return value

    block_type = str(value.get("type") or "").lower()
    if block_type == "image_ref":
        # Preserve a valid reference, but still reject accidental byte fields.
        return {
            str(key): sanitize_trace_payload(item, artifact_root=artifact_root)
            for key, item in value.items()
            if str(key).lower() not in BASE64_KEYS
        }

    existing_ref = value.get("artifact_ref")
    if isinstance(existing_ref, dict):
        normalized_ref = {
            str(key): sanitize_trace_payload(item, artifact_root=artifact_root)
            for key, item in existing_ref.items()
            if str(key).lower() not in BASE64_KEYS and item is not None
        }
        normalized_ref.setdefault("mime_type", str(value.get("mime_type") or "image/jpeg"))
        if value.get("detail"):
            normalized_ref.setdefault("detail", str(value["detail"]))
        source = existing_ref.get("path")
        if "status" not in normalized_ref and isinstance(source, str) and source:
            path = _path_from_source(source)
            root = Path(artifact_root).expanduser().resolve() if artifact_root else None
            if path is not None:
                resolved = path.expanduser()
                if not resolved.is_absolute() and root is not None:
                    resolved = root / resolved
                resolved = resolved.resolve()
                outside_root = False
                if root is not None:
                    try:
                        normalized_ref["path"] = resolved.relative_to(root).as_posix()
                    except ValueError:
                        outside_root = True
                        normalized_ref["path"] = str(resolved)
                normalized_ref["status"] = (
                    "external" if outside_root and resolved.is_file() else "available" if resolved.is_file() else "missing"
                )
        normalized_ref["type"] = "image_ref"
        return normalized_ref

    contains_inline = any(_is_inline_image(value.get(key)) for key in ("url", "image_url"))
    contains_bytes = any(str(key).lower() in BASE64_KEYS for key in value)
    is_image_mapping = (
        block_type in {"image", "input_image"}
        or contains_inline
        or (
            contains_bytes
            and any(key in value for key in ("mime_type", "media_type", "image_url", "url"))
        )
    )
    if is_image_mapping:
        return make_image_ref(
            _mapping_image_source(value),
            artifact_root=artifact_root,
            mime_type=str(value.get("mime_type") or value.get("media_type") or "image/jpeg"),
            detail=str(value.get("detail")) if value.get("detail") else None,
        )

    cleaned: dict[str, Any] = {}
    for key, item in value.items():
        key_str = str(key)
        if key_str.lower() in BASE64_KEYS:
            continue
        cleaned[key_str] = sanitize_trace_payload(item, artifact_root=artifact_root)
    return cleaned


def iter_image_refs(value: Any) -> Iterable[dict[str, Any]]:
    if isinstance(value, dict):
        if value.get("type") == "image_ref":
            yield value
            return
        for item in value.values():
            yield from iter_image_refs(item)
    elif isinstance(value, list):
        for item in value:
            yield from iter_image_refs(item)


def build_evidence_index(*payloads: Any) -> list[dict[str, Any]]:
    """Return de-duplicated image references in their first-seen order."""
    seen: set[tuple[Any, ...]] = set()
    evidence: list[dict[str, Any]] = []
    for payload in payloads:
        for ref in iter_image_refs(payload):
            key = (ref.get("artifact_id"), ref.get("path"), ref.get("status"))
            if key in seen:
                continue
            seen.add(key)
            item = dict(ref)
            item["evidence_id"] = f"evidence_{len(evidence) + 1:04d}"
            evidence.append(item)
    return evidence


def find_trace_safety_issues(value: Any) -> list[str]:
    """Find persistence violations after sanitization."""
    issues: set[str] = set()

    def visit(item: Any, key: str = "") -> None:
        if isinstance(item, bytes):
            issues.add("binary_payload_present")
            return
        if isinstance(item, str):
            if "data:image/" in item.lower():
                issues.add("inline_image_present")
            if key.lower() in BASE64_KEYS and item:
                issues.add("base64_field_present")
            return
        if isinstance(item, dict):
            for child_key, child in item.items():
                if str(child_key).lower() in BASE64_KEYS:
                    issues.add("base64_field_present")
                visit(child, str(child_key))
        elif isinstance(item, list):
            for child in item:
                visit(child, key)

    visit(value)
    return sorted(issues)


def classify_trace_quality(
    *,
    correct: bool,
    pred_answer: Any,
    agent_history: Any,
    evidence_index: list[dict[str, Any]],
    agent_error: bool = False,
    judge_reason: str = "",
    artifact_mode: str = "reference",
) -> dict[str, Any]:
    """Assign a conservative, non-destructive trace training disposition."""
    issues = find_trace_safety_issues(agent_history)
    if agent_error or "Agent 执行失败" in (judge_reason or ""):
        issues.append("agent_execution_failed")
    if not str(pred_answer or "").strip():
        issues.append("empty_answer")
    if not isinstance(agent_history, list) or not agent_history:
        issues.append("empty_agent_history")
    if artifact_mode != "off":
        if not evidence_index:
            issues.append("missing_evidence_reference")
        elif any(ref.get("status") != "available" for ref in evidence_index):
            issues.append("unreplayable_image_reference")

    issues = sorted(set(issues))
    if "agent_execution_failed" in issues:
        status = "failed"
    elif bool(correct) and not issues:
        status = "trainable"
    else:
        status = "quarantined"
    return {
        "status": status,
        "trainable": status == "trainable",
        "issues": issues,
    }


def dumps_without_inline_images(value: Any) -> str:
    """Convenience helper used by tests and validators."""
    return json.dumps(sanitize_trace_payload(value), ensure_ascii=False)
