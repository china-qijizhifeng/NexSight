#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SKILL="$ROOT/skills/annotate-long-video"
SCRIPT_DIR="$SKILL/scripts"
RUN="$ROOT/benchmarks/annotations/videomme_long_finegrained_sftpilot_chat_20260813"
SOURCE="$ROOT/benchmarks/manifests/videomme_video_agent.jsonl"
OLD_SELECTION="$ROOT/benchmarks/annotations/videomme_long_finegrained_v1/selection.jsonl"
OLD_ACCEPTED="$ROOT/benchmarks/annotations/videomme_long_finegrained_v1/accepted_final/accepted_annotations.jsonl"
OLD_EVAL="$ROOT/benchmarks/annotations/videomme_long_finegrained_v1/dataset_bundle/eval.jsonl"
PYTHON_BIN="${PYTHON_BIN:-python3}"

: "${ANNOTATION_API_KEY:?ANNOTATION_API_KEY must be set}"
: "${ANNOTATION_BASE_URL:?ANNOTATION_BASE_URL must be set}"
: "${ANNOTATION_MODEL:?ANNOTATION_MODEL must be set}"

mkdir -p "$RUN"

echo "[1/15] Filtering source videos not present in v1 selection"
"$PYTHON_BIN" - "$SOURCE" "$OLD_SELECTION" "$RUN/source_filtered.jsonl" <<'PY'
import json, sys
from pathlib import Path

source, old_selection, output = map(Path, sys.argv[1:])
old = {str(json.loads(line)["video_id"]) for line in old_selection.read_text().splitlines() if line.strip()}
seen = set()
rows = []
for line in source.read_text().splitlines():
    if not line.strip():
        continue
    obj = json.loads(line)
    metadata = obj.get("metadata") or {}
    if metadata.get("duration") != "long":
        continue
    vid = str(metadata.get("video_id") or "")
    if not vid or vid in old or vid in seen:
        continue
    seen.add(vid)
    rows.append(obj)
output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows))
print(json.dumps({"long_video_records": len(rows), "unique_videos": len(seen), "excluded_old": len(old)}))
PY

"$PYTHON_BIN" "$SCRIPT_DIR/select_videomme_long.py" \
  --input "$RUN/source_filtered.jsonl" \
  --output-dir "$RUN" \
  --count 20 \
  --seed nexvideoagent-sftpilot-chat-20260813

"$PYTHON_BIN" "$SCRIPT_DIR/extract_storyboards.py" \
  --selection "$RUN/selection.jsonl" \
  --output-dir "$RUN/storyboards" \
  --frames 72

summary_ok=0
for summary_attempt in 1 2 3 4; do
  if "$PYTHON_BIN" "$SCRIPT_DIR/summarize_storyboards.py" \
  --selection "$RUN/selection.jsonl" \
  --storyboard-root "$RUN/storyboards" \
  --output-dir "$RUN/model_runs/sheet_summaries" \
  --run-id sheet-observations-gpt56sol-xhigh \
  --model "$ANNOTATION_MODEL" \
  --base-url "$ANNOTATION_BASE_URL" \
  --reasoning-effort xhigh \
  --threads 10 \
  --timeout 300 \
  --retries 2 \
  --resume; then
    summary_ok=1
    break
  fi
  echo "[summary retry] attempt ${summary_attempt}/4 had failures; retrying non-ok sheets" >&2
  sleep 5
done
if [[ "$summary_ok" != 1 ]]; then
  echo "[summary] failed after retries; preserving partial artifacts" >&2
  exit 1
fi

"$PYTHON_BIN" "$SCRIPT_DIR/compact_summaries.py" \
  --input "$RUN/model_runs/sheet_summaries/summaries.jsonl" \
  --output "$RUN/model_runs/sheet_summaries/summaries_compact.jsonl" \
  --manifest "$RUN/model_runs/sheet_summaries/compaction_run.json"

run_candidate_round() {
  local round="$1"
  local output_dir="$RUN/model_runs/candidates_${round}"
  local evidence_dir="$RUN/evidence_${round}"
  local verify_dir="$RUN/model_runs/blind_verification_${round}"
  local canonical="$output_dir/candidates_canonical.jsonl"
  mkdir -p "$output_dir" "$evidence_dir" "$verify_dir"

  echo "[candidate:$round] generate"
  local avoid_args=(--avoid-candidates "$OLD_ACCEPTED" --avoid-candidates "$OLD_EVAL")
  if [[ "$round" != "primary" ]]; then
    avoid_args+=(--avoid-candidates "$RUN/model_runs/candidates_primary/candidates_canonical.jsonl")
  fi
  "$PYTHON_BIN" "$SCRIPT_DIR/generate_from_summaries.py" \
    --selection "$RUN/selection.jsonl" \
    --summaries "$RUN/model_runs/sheet_summaries/summaries_compact.jsonl" \
    "${avoid_args[@]}" \
    --output-dir "$output_dir" \
    --run-id "candidates-${round}-gpt56sol-xhigh" \
    --questions-per-video 2 \
    --model "$ANNOTATION_MODEL" \
    --base-url "$ANNOTATION_BASE_URL" \
    --reasoning-effort xhigh \
    --threads 10 \
    --timeout 300 \
    --retries 2 \
    --resume

  "$PYTHON_BIN" "$SCRIPT_DIR/canonicalize_event_order.py" \
    --input "$output_dir/candidates.jsonl" \
    --output "$canonical" \
    --manifest "$output_dir/canonicalization_run.json"

  echo "[candidate:$round] extract evidence"
  "$PYTHON_BIN" "$SCRIPT_DIR/extract_candidate_evidence.py" \
    --selection "$RUN/selection.jsonl" \
    --candidates "$canonical" \
    --output-dir "$evidence_dir"

  "$PYTHON_BIN" "$SCRIPT_DIR/validate_annotations.py" \
    --selection "$RUN/selection.jsonl" \
    --annotations "$evidence_dir/candidates_with_evidence.jsonl" \
    --artifact-root "$evidence_dir" \
    --report "$evidence_dir/candidate_validation.json" \
    --stage candidate || echo "[candidate:$round] validation found rejected candidates; filtering them"

  "$PYTHON_BIN" - "$evidence_dir/candidates_with_evidence.jsonl" "$evidence_dir/candidate_validation.json" "$evidence_dir/candidates_valid.jsonl" <<'PY'
import json, sys
from pathlib import Path
source, report_path, output = map(Path, sys.argv[1:])
report = json.loads(report_path.read_text())
rejected = {str(item.get("item_id")) for item in report.get("items", []) if any(issue.get("level") == "error" for issue in item.get("issues", []))}
kept = []
for line in source.read_text().splitlines():
    if not line.strip(): continue
    obj = json.loads(line)
    item_id = str(obj.get("annotation_id") or obj.get("candidate_id") or "")
    if item_id not in rejected: kept.append(obj)
output.write_text("".join(json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n" for obj in kept))
print(json.dumps({"input": len(kept) + len(rejected), "rejected": len(rejected), "kept": len(kept), "rejected_ids": sorted(rejected)}))
PY

  echo "[candidate:$round] blind verify"
  "$PYTHON_BIN" "$SCRIPT_DIR/verify_candidates.py" \
    --selection "$RUN/selection.jsonl" \
    --candidates "$evidence_dir/candidates_valid.jsonl" \
    --artifact-root "$evidence_dir" \
    --output-dir "$verify_dir" \
    --run-id "blind-verification-${round}-gpt56sol-xhigh" \
    --model "$ANNOTATION_MODEL" \
    --base-url "$ANNOTATION_BASE_URL" \
    --reasoning-effort xhigh \
    --threads 10 \
    --timeout 300 \
    --retries 2 \
    --resume
}

run_candidate_round primary
run_candidate_round replacement01

echo "[assembly] assembling exact 2-per-video model-verified pool"
"$PYTHON_BIN" "$SCRIPT_DIR/assemble_verified_candidates.py" \
  --selection "$RUN/selection.jsonl" \
  --input "primary=$RUN/model_runs/blind_verification_primary/verified_candidates.jsonl" \
  --input "replacement01=$RUN/model_runs/blind_verification_replacement01/verified_candidates.jsonl" \
  --artifact-root "primary=$RUN/evidence_primary" \
  --artifact-root "replacement01=$RUN/evidence_replacement01" \
  --output-dir "$RUN/final_review_pool" \
  --expected-videos 20 \
  --items-per-video 2

"$PYTHON_BIN" "$SCRIPT_DIR/prepare_blind_review.py" \
  --selection "$RUN/selection.jsonl" \
  --candidates "$RUN/final_review_pool/model_verified_candidates.jsonl" \
  --artifact-root "$RUN/final_review_pool" \
  --output-dir "$RUN/blind_visual_review"

"$PYTHON_BIN" "$SCRIPT_DIR/validate_annotations.py" \
  --selection "$RUN/selection.jsonl" \
  --annotations "$RUN/final_review_pool/model_verified_candidates.jsonl" \
  --artifact-root "$RUN/final_review_pool" \
  --report "$RUN/final_review_pool/model_verified_validation.json" \
  --stage candidate \
  --expected-videos 20 \
  --min-items-per-video 2

"$PYTHON_BIN" - "$RUN" <<'PY'
import hashlib, json, sys
from collections import Counter
from pathlib import Path

run = Path(sys.argv[1])
def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
def count(path):
    if not path.is_file(): return 0
    return sum(1 for line in path.open() if line.strip())
sel = run / "selection.jsonl"
primary = run / "model_runs/candidates_primary/candidates.jsonl"
replacement = run / "model_runs/candidates_replacement01/candidates.jsonl"
verified = run / "final_review_pool/model_verified_candidates.jsonl"
queue = run / "blind_visual_review/blind_review_queue.jsonl"
summary = {
    "run": str(run.resolve()),
    "selected_videos": count(sel),
    "primary_candidates": count(primary),
    "replacement_candidates": count(replacement),
    "model_verified_candidates": count(verified),
    "blind_review_queue_items": count(queue),
    "artifacts": {
        "selection": {"path": str(sel), "sha256": sha(sel)},
        "model_verified": {"path": str(verified), "sha256": sha(verified)},
        "blind_review_queue": {"path": str(queue), "sha256": sha(queue)},
    },
    "accepted_generated": False,
    "note": "Accepted status requires independent human or Codex visual blind review.",
}
(run / "production_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY

echo "[done] Chat Completions SFT pilot production finished"
