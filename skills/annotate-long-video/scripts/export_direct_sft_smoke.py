#!/usr/bin/env python3
"""Export a small evidence-aligned direct-video SFT smoke set.

This exporter is intentionally for draft inspection. It never upgrades candidate
verification state and labels every record ``draft_smoke_unverified``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_no}")
            yield value


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def atomic_write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, path)


def answer_to_text(answer: dict[str, Any]) -> str:
    kind = answer.get("kind")
    value = answer.get("value")
    if kind == "boolean":
        if not isinstance(value, bool):
            raise ValueError(f"Boolean answer has non-boolean value: {value!r}")
        return "yes" if value else "no"
    if kind == "ordered_list":
        if not isinstance(value, list):
            raise ValueError(f"Ordered-list answer has non-list value: {value!r}")
        return ",".join(str(item) for item in value)
    if kind in {"timestamp", "duration"}:
        return f"{value}s"
    return str(value)


def clip_bounds(
    evidence: dict[str, Any], duration_sec: float, minimum_window_sec: float
) -> tuple[float, float]:
    start = float(evidence["start_sec"])
    end = float(evidence["end_sec"])
    center = (start + end) / 2.0
    width = max(end - start, minimum_window_sec)
    clip_start = max(0.0, center - width / 2.0)
    clip_end = min(duration_sec, center + width / 2.0)
    if clip_end - clip_start < minimum_window_sec:
        if clip_start == 0.0:
            clip_end = min(duration_sec, minimum_window_sec)
        else:
            clip_start = max(0.0, duration_sec - minimum_window_sec)
    return round(clip_start, 3), round(clip_end, 3)


def render_clip(source: Path, output: Path, start_sec: float, end_sec: float) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + ".tmp" + output.suffix)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start_sec:.3f}",
        "-i",
        str(source),
        "-t",
        f"{end_sec - start_sec:.3f}",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    subprocess.run(command, check=True)
    os.replace(temporary, output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--candidate-ids", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--teacher-model", default="gpt-5.6-sol")
    parser.add_argument("--minimum-window-sec", type=float, default=8.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    selection_path = args.selection.resolve()
    candidates_path = args.candidates.resolve()
    output_dir = args.output_dir.resolve()
    requested_ids = [x.strip() for x in args.candidate_ids.split(",") if x.strip()]
    if not requested_ids or len(requested_ids) != len(set(requested_ids)):
        raise ValueError("--candidate-ids must contain unique IDs")

    selection = {str(row["video_id"]): row for row in iter_jsonl(selection_path)}
    candidates = {
        str(row["candidate_id"]): row for row in iter_jsonl(candidates_path)
    }
    missing = [candidate_id for candidate_id in requested_ids if candidate_id not in candidates]
    if missing:
        raise ValueError(f"Unknown candidate IDs: {missing}")

    records: list[dict[str, Any]] = []
    clip_manifest: list[dict[str, Any]] = []
    for candidate_id in requested_ids:
        candidate = candidates[candidate_id]
        video_id = str(candidate["video_id"])
        source = selection[video_id]
        video_path = Path(str(source["video_path"])).resolve()
        duration_sec = float(source["probe"]["duration_sec"])
        content: list[dict[str, Any]] = []
        segments: list[dict[str, Any]] = []
        for evidence_index, evidence in enumerate(candidate["evidence"], 1):
            start_sec, end_sec = clip_bounds(
                evidence, duration_sec, args.minimum_window_sec
            )
            clip_path = output_dir / "clips" / candidate_id / f"clip_{evidence_index:02d}.mp4"
            if not (args.resume and clip_path.is_file()):
                render_clip(video_path, clip_path, start_sec, end_sec)
            clip_hash = sha256_file(clip_path)
            content.append({"type": "video", "video": str(clip_path)})
            segment = {
                "index": evidence_index,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "role": evidence["role"],
                "clip_path": str(clip_path),
                "clip_sha256": clip_hash,
                "audio_included": False,
            }
            segments.append(segment)
            clip_manifest.append({"candidate_id": candidate_id, **segment})
        content.append(
            {
                "type": "text",
                "text": (
                    f"{candidate['question']}\n\n"
                    "Return only the final answer inside <answer>...</answer>."
                ),
            }
        )
        records.append(
            {
                "messages": [
                    {"role": "user", "content": content},
                    {
                        "role": "assistant",
                        "content": f"<answer>{answer_to_text(candidate['answer'])}</answer>",
                    },
                ],
                "metadata": {
                    "candidate_id": candidate_id,
                    "video_id": video_id,
                    "video_sha256": source["video_sha256"],
                    "domain": source["domain"],
                    "sub_category": source["sub_category"],
                    "task_type": candidate["task_type"],
                    "primary_capability": candidate.get("primary_capability"),
                    "answer_kind": candidate["answer"]["kind"],
                    "teacher_model": args.teacher_model,
                    "reasoning_content_included": False,
                    "verification_status": "draft_smoke_unverified",
                    "media_view": "evidence_aligned_multi_clip_visual_only",
                    "segments": segments,
                },
            }
        )

    output_path = output_dir / "direct_sft_smoke.jsonl"
    clips_path = output_dir / "clips_manifest.jsonl"
    atomic_write_jsonl(output_path, records)
    atomic_write_jsonl(clips_path, clip_manifest)
    manifest = {
        "schema_version": "1.0",
        "run_type": "direct_video_sft_draft_smoke",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "draft_smoke_unverified",
        "teacher_model": args.teacher_model,
        "reasoning_content_included": False,
        "selection_path": str(selection_path),
        "selection_sha256": sha256_file(selection_path),
        "candidates_path": str(candidates_path),
        "candidates_sha256": sha256_file(candidates_path),
        "candidate_ids": requested_ids,
        "records": len(records),
        "clips": len(clip_manifest),
        "minimum_window_sec": args.minimum_window_sec,
        "audio_included": False,
        "output_path": str(output_path),
        "output_sha256": sha256_file(output_path),
        "clips_manifest_path": str(clips_path),
        "clips_manifest_sha256": sha256_file(clips_path),
        "script_sha256": sha256_file(Path(__file__)),
    }
    atomic_write_json(output_dir / "manifest.json", manifest)
    print(json.dumps({"records": len(records), "clips": len(clip_manifest)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
