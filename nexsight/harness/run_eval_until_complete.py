#!/usr/bin/env python3
"""Run eval_traffic_open_qa repeatedly until every benchmark qid has an output.

This wrapper is intentionally small: eval_traffic_open_qa remains responsible for
agent execution, resume, and result writing. With --skip_agent_errors passed
through to eval, agent execution failures are not written, so the next loop
automatically retries those qids.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def load_data_qids(path: Path) -> list[str]:
    qids: list[str] = []
    for idx, obj in enumerate(iter_jsonl(path) or []):
        qids.append(str(obj.get("question_id", idx)))
    return qids


def load_done_qids(path: Path) -> set[str]:
    done: set[str] = set()
    for obj in iter_jsonl(path) or []:
        qid = obj.get("question_id")
        if qid is not None:
            done.add(str(qid))
    return done


def remove_summary(out_path: Path, summary_out: str) -> None:
    if summary_out:
        summary_path = Path(summary_out)
        if not summary_path.is_absolute():
            summary_path = Path.cwd() / summary_path
    else:
        summary_path = out_path.with_name(out_path.stem + "_summary.json")
    summary_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Loop eval_traffic_open_qa until all qids are written.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--summary_out", default="")
    parser.add_argument("--max_rounds", type=int, default=0, help="0 means unlimited")
    parser.add_argument("--sleep_seconds", type=float, default=5.0)
    parser.add_argument("--eval_script", default="eval_traffic_open_qa.py")
    parser.add_argument("eval_args", nargs=argparse.REMAINDER, help="Arguments passed to eval_traffic_open_qa.py")
    args = parser.parse_args()

    if args.eval_args and args.eval_args[0] == "--":
        args.eval_args = args.eval_args[1:]
    if args.eval_args and args.eval_args[0].endswith(".py"):
        args.eval_script = args.eval_args[0]
        args.eval_args = args.eval_args[1:]

    data_path = Path(args.data)
    out_path = Path(args.out)
    if not data_path.is_absolute():
        data_path = Path.cwd() / data_path
    if not out_path.is_absolute():
        out_path = Path.cwd() / out_path

    all_qids = load_data_qids(data_path)
    all_qid_set = set(all_qids)
    total = len(all_qid_set)
    if total == 0:
        print(f"[until-complete] no qids found in {data_path}", flush=True)
        return 1

    round_idx = 0
    last_done = -1
    stagnant_rounds = 0

    while True:
        done = load_done_qids(out_path)
        missing = [qid for qid in all_qids if qid not in done]
        print(
            f"[until-complete] status before round {round_idx + 1}: "
            f"done={len(done & all_qid_set)}/{total}, missing={len(missing)}",
            flush=True,
        )
        if not missing:
            print("[until-complete] complete", flush=True)
            return 0

        if args.max_rounds and round_idx >= args.max_rounds:
            print("[until-complete] reached max_rounds", flush=True)
            return 2

        remove_summary(out_path, args.summary_out)
        cmd = [sys.executable, args.eval_script, *args.eval_args]
        print("[until-complete] running:", " ".join(cmd), flush=True)
        rc = subprocess.run(cmd, env=os.environ.copy()).returncode
        round_idx += 1

        done_after = load_done_qids(out_path)
        done_count = len(done_after & all_qid_set)
        print(f"[until-complete] round {round_idx} exit={rc}; done={done_count}/{total}", flush=True)

        if done_count <= last_done:
            stagnant_rounds += 1
        else:
            stagnant_rounds = 0
        last_done = done_count

        if stagnant_rounds and stagnant_rounds % 5 == 0:
            print(
                f"[until-complete] no new completed qids for {stagnant_rounds} rounds; continuing",
                flush=True,
            )

        time.sleep(max(0.0, args.sleep_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
