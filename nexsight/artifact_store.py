"""Content-addressed image artifacts for video-understanding tool traces.

The store deliberately accepts encoded bytes.  Callers can therefore encode a
frame once, persist those exact bytes, and independently build an in-memory
data URL for the current model request.  No trace consumer needs to decode a
base64 payload merely to recover an image.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

from .paths import runtime_root

try:
    import fcntl
except ImportError:  # pragma: no cover - NexVideoAgent runs on Linux
    fcntl = None  # type: ignore[assignment]


DEFAULT_ARTIFACT_ROOT = runtime_root()
ARTIFACT_ROOT_ENV = "NEXVIDEO_ARTIFACT_ROOT"
ARTIFACT_RUN_ID_ENV = "NEXVIDEO_RUN_ID"
ARTIFACT_STORE_GLOBAL_KEY = "video_artifact_store"


def _safe_component(value: object, fallback: str) -> str:
    text = str(value or "").strip()
    if not text:
        text = fallback
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._")
    return text[:160] or fallback


class ArtifactStore:
    """Persist encoded images once and append lightweight observation records."""

    def __init__(self, root: str | os.PathLike[str], *, run_id: str = "standalone") -> None:
        self.root = Path(root).expanduser().resolve()
        self.run_id = _safe_component(run_id, "standalone")
        self.objects_dir = self.root / "objects" / "sha256"
        self.manifest_path = self.root / "runs" / self.run_id / "manifest.jsonl"
        self.objects_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self._thread_lock = threading.Lock()

    def put_jpeg(
        self,
        jpeg_bytes: bytes,
        *,
        tool_name: str,
        video_path: str | os.PathLike[str],
        frame_index: int,
        timestamp_sec: float,
        question_id: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Store JPEG bytes and return a JSON-serializable path reference.

        Object files are content-addressed, so repeated observations of the same
        encoded frame share one file.  The manifest still records every tool
        observation because its timestamp/question context is useful for audits.
        """

        if not isinstance(jpeg_bytes, bytes) or not jpeg_bytes:
            raise ValueError("jpeg_bytes must be non-empty bytes")

        digest = sha256(jpeg_bytes).hexdigest()
        relative_path = Path("objects") / "sha256" / digest[:2] / f"{digest}.jpg"
        object_path = self.root / relative_path
        object_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_object_once(object_path, jpeg_bytes)

        artifact_ref: dict[str, Any] = {
            "artifact_id": f"sha256:{digest}",
            "path": relative_path.as_posix(),
            "sha256": digest,
            "mime_type": "image/jpeg",
            "byte_size": len(jpeg_bytes),
            "tool_name": str(tool_name),
            "frame_index": int(frame_index),
            "timestamp_sec": round(float(timestamp_sec), 6),
        }
        if question_id:
            artifact_ref["question_id"] = str(question_id)

        manifest_record: dict[str, Any] = {
            **artifact_ref,
            "run_id": self.run_id,
            "video_path": str(video_path),
            "recorded_at_unix_ns": time.time_ns(),
        }
        if extra:
            manifest_record["extra"] = dict(extra)
        self._append_manifest(manifest_record)
        return artifact_ref

    def resolve(self, artifact_ref: Mapping[str, Any]) -> Path:
        """Resolve and validate an artifact path relative to this store."""

        relative = Path(str(artifact_ref["path"]))
        if relative.is_absolute():
            raise ValueError("artifact_ref.path must be relative to the artifact root")
        resolved = (self.root / relative).resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise ValueError("artifact_ref.path escapes the artifact root") from exc
        return resolved

    def _write_object_once(self, destination: Path, payload: bytes) -> None:
        if destination.exists():
            return
        temporary = destination.with_name(
            f".{destination.name}.{os.getpid()}.{threading.get_ident()}.{uuid4().hex}.tmp",
        )
        try:
            with temporary.open("xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            # Replacing an identical content-addressed object is harmless if a
            # concurrent process won the race between exists() and replace().
            os.replace(temporary, destination)
        finally:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass

    def _append_manifest(self, record: Mapping[str, Any]) -> None:
        line = (json.dumps(dict(record), ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with self._thread_lock, self.manifest_path.open("ab") as handle:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
            finally:
                if fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def get_artifact_store(agent_state: Any | None = None) -> ArtifactStore:
    """Return the run-scoped store, caching it in ``AgentState`` when present."""

    if agent_state is not None:
        existing = agent_state.get_global_value(ARTIFACT_STORE_GLOBAL_KEY, None)
        if isinstance(existing, ArtifactStore):
            return existing
        configured_root = (
            agent_state.get_context_value("artifact_root", None)
            or agent_state.get_global_value("artifact_root", None)
        )
        configured_run_id = (
            agent_state.get_context_value("run_name", None)
            or agent_state.get_context_value("artifact_run_id", None)
            or agent_state.get_global_value("artifact_run_id", None)
        )
    else:
        configured_root = None
        configured_run_id = None

    root = configured_root or os.getenv(ARTIFACT_ROOT_ENV) or DEFAULT_ARTIFACT_ROOT
    run_id = configured_run_id or os.getenv(ARTIFACT_RUN_ID_ENV)
    if not run_id and agent_state is not None:
        run_id = getattr(agent_state, "agent_name", None)
    store = ArtifactStore(root, run_id=str(run_id or "standalone"))

    if agent_state is not None:
        agent_state.set_global_value(ARTIFACT_STORE_GLOBAL_KEY, store)
    return store


def get_question_id(agent_state: Any | None) -> str | None:
    if agent_state is None:
        return None
    value = agent_state.get_context_value("question_id", None)
    return str(value) if value is not None and str(value) else None
