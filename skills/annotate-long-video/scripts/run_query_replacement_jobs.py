#!/usr/bin/env python3
"""Run prepared replacement-generation jobs sequentially for one content domain."""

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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--content-domain", required=True)
    parser.add_argument("--generator-script", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--reasoning-effort", default="xhigh")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()

    if not os.getenv("ANNOTATION_API_KEY"):
        raise ValueError("ANNOTATION_API_KEY is required")
    jobs_path = args.jobs.resolve()
    generator_script = args.generator_script.resolve()
    jobs = [
        job
        for job in iter_jsonl(jobs_path)
        if job.get("content_domain") == args.content_domain
    ]
    if not jobs:
        raise ValueError(f"No jobs for content domain {args.content_domain!r}")

    results = []
    for index, job in enumerate(jobs, 1):
        output_dir = Path(job["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        command = [
            "python",
            str(generator_script),
            "--selection",
            job["selection"],
            "--summaries",
            job["summaries"],
            "--output-dir",
            job["output_dir"],
            "--run-id",
            job["run_id"],
            "--questions-per-video",
            str(job["questions_per_video"]),
            "--task-focus",
            job["task_focus"],
            "--video-ids",
            ",".join(job["video_ids"]),
            "--model",
            args.model,
            "--base-url",
            args.base_url,
            "--reasoning-effort",
            args.reasoning_effort,
            "--threads",
            str(args.threads),
            "--timeout",
            str(args.timeout),
            "--retries",
            str(args.retries),
            "--resume",
        ]
        avoid_candidates = job.get("avoid_candidates") or []
        if isinstance(avoid_candidates, str):
            avoid_candidates = [avoid_candidates]
        for avoid_path in avoid_candidates:
            command.extend(["--avoid-candidates", str(avoid_path)])
        print(
            f"[{index:02d}/{len(jobs):02d}] {job['job_label']}: "
            f"{len(job['video_ids'])} videos",
            flush=True,
        )
        completed = subprocess.run(command, check=False)
        candidate_run = output_dir / "candidate_run.json"
        run_summary = (
            json.loads(candidate_run.read_text(encoding="utf-8"))
            if candidate_run.is_file()
            else {}
        )
        result = {
            "job_label": job["job_label"],
            "returncode": completed.returncode,
            "video_count": len(job["video_ids"]),
            "candidate_count": run_summary.get("candidate_count", 0),
            "successful_videos": run_summary.get("successful_videos", 0),
            "failure_count": len(run_summary.get("failures") or []),
            "candidate_run": str(candidate_run),
        }
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)

    manifest = {
        "schema_version": "1.0",
        "run_type": "replacement_generation_domain_driver",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "jobs_path": str(jobs_path),
        "jobs_sha256": sha256_file(jobs_path),
        "content_domain": args.content_domain,
        "model": args.model,
        "base_url": args.base_url,
        "reasoning_effort": args.reasoning_effort,
        "threads_per_job": args.threads,
        "jobs": results,
        "job_count": len(results),
        "candidate_count": sum(value["candidate_count"] for value in results),
        "failed_jobs": sum(value["returncode"] != 0 for value in results),
        "failed_videos": sum(value["failure_count"] for value in results),
    }
    output_root = jobs_path.parent / "domain_drivers"
    safe_domain = args.content_domain.lower().replace(" & ", "_").replace(" ", "_")
    atomic_write_json(output_root / f"{safe_domain}.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
