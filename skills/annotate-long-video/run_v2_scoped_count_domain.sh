#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SKILL="$ROOT/skills/annotate-long-video"
SCRIPTS="$SKILL/scripts"
RUN_ROOT="$ROOT/benchmarks/annotations/videomme_long_finegrained_v2_core270_20260822"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DOMAIN_SLUG="${1:?domain slug is required}"
WORK_TAG="${2:-scoped_count_v2}"
VIDEO_LIMIT="${3:-0}"
VIDEO_IDS="${4:-}"
THREADS="${ANNOTATION_THREADS:-6}"

: "${ANNOTATION_API_KEY:?ANNOTATION_API_KEY must be set}"
: "${ANNOTATION_BASE_URL:?ANNOTATION_BASE_URL must be set}"
: "${ANNOTATION_MODEL:?ANNOTATION_MODEL must be set}"

DOMAIN_RUN="$RUN_ROOT/domains/$DOMAIN_SLUG"
WORK="$DOMAIN_RUN/$WORK_TAG"
OLD_ACCEPTED="$ROOT/benchmarks/annotations/videomme_long_finegrained_balanced18_20260818/final_bundle_108/accepted_annotations.jsonl"
OLD_EVAL="$ROOT/benchmarks/annotations/videomme_long_finegrained_balanced18_20260818/final_bundle_108/eval.jsonl"
mkdir -p "$WORK/candidates" "$WORK/evidence" "$WORK/verification"

GENERATE_ARGS=(
  --selection "$DOMAIN_RUN/selection.jsonl"
  --summaries "$DOMAIN_RUN/model_runs/sheet_summaries/summaries_compact.jsonl"
  --avoid-candidates "$OLD_ACCEPTED"
  --avoid-candidates "$OLD_EVAL"
  --output-dir "$WORK/candidates"
  --run-id "v2-core270-$DOMAIN_SLUG-$WORK_TAG"
  --questions-per-video 1
  --task-focus cross_window_count
  --model "$ANNOTATION_MODEL"
  --base-url "$ANNOTATION_BASE_URL"
  --reasoning-effort xhigh
  --threads "$THREADS"
  --timeout 600
  --retries 3
  --resume
)
if [[ "$WORK_TAG" != "scoped_count_v2" ]]; then
  for prior in "$DOMAIN_RUN"/scoped_count_*/candidates/candidates.jsonl; do
    if [[ -s "$prior" && "$prior" != "$WORK/candidates/candidates.jsonl" ]]; then
      GENERATE_ARGS+=(--avoid-candidates "$prior")
    fi
  done
fi
if (( VIDEO_LIMIT > 0 )); then
  GENERATE_ARGS+=(--limit "$VIDEO_LIMIT")
fi
if [[ -n "$VIDEO_IDS" ]]; then
  GENERATE_ARGS+=(--video-ids "$VIDEO_IDS")
fi

"$PYTHON_BIN" "$SCRIPTS/generate_from_summaries.py" "${GENERATE_ARGS[@]}"

"$PYTHON_BIN" "$SCRIPTS/canonicalize_event_order.py" \
  --input "$WORK/candidates/candidates.jsonl" \
  --output "$WORK/candidates/candidates_canonical.jsonl" \
  --manifest "$WORK/candidates/canonicalization_run.json" --skip-invalid \
  --rejected-output "$WORK/candidates/canonicalization_rejected.jsonl"

"$PYTHON_BIN" "$SCRIPTS/extract_candidate_evidence.py" \
  --selection "$DOMAIN_RUN/selection.jsonl" \
  --candidates "$WORK/candidates/candidates_canonical.jsonl" \
  --output-dir "$WORK/evidence" || true

"$PYTHON_BIN" "$SCRIPTS/validate_annotations.py" \
  --selection "$DOMAIN_RUN/selection.jsonl" \
  --annotations "$WORK/evidence/candidates_with_evidence.jsonl" \
  --artifact-root "$WORK/evidence" \
  --report "$WORK/evidence/candidate_validation.json" --stage candidate || true

"$PYTHON_BIN" - "$WORK/evidence/candidates_with_evidence.jsonl" \
  "$WORK/evidence/candidate_validation.json" "$WORK/evidence/candidates_valid.jsonl" <<'PY'
import json, sys
from pathlib import Path
source, report_path, output = map(Path, sys.argv[1:])
report = json.loads(report_path.read_text())
bad = {
    str(item.get("item_id"))
    for item in report.get("items", [])
    if any(issue.get("level") == "error" for issue in item.get("issues", []))
}
rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
kept = [row for row in rows if str(row.get("candidate_id") or "") not in bad]
output.write_text(
    "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in kept)
)
print(json.dumps({"input": len(rows), "rejected": len(bad), "kept": len(kept)}))
PY

"$PYTHON_BIN" "$SCRIPTS/verify_candidates.py" \
  --selection "$DOMAIN_RUN/selection.jsonl" \
  --candidates "$WORK/evidence/candidates_valid.jsonl" \
  --artifact-root "$WORK/evidence" --output-dir "$WORK/verification" \
  --run-id "v2-core270-$DOMAIN_SLUG-$WORK_TAG-verify" \
  --model "$ANNOTATION_MODEL" --base-url "$ANNOTATION_BASE_URL" \
  --reasoning-effort xhigh --threads "$THREADS" --timeout 600 --retries 3 \
  --resume || true

test -s "$WORK/verification/verified_candidates.jsonl"
"$PYTHON_BIN" "$SCRIPTS/reconcile_blind_answers.py" \
  --input "$WORK/verification/verified_candidates.jsonl" \
  --output "$WORK/verification/reconciled_candidates.jsonl" \
  --report "$WORK/verification/reconciliation_report.json"
touch "$WORK/SCOPED_COUNT_V2_COMPLETE"
