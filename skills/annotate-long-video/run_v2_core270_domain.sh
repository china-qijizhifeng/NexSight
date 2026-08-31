#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SKILL="$ROOT/skills/annotate-long-video"
SCRIPTS="$SKILL/scripts"
RUN_ROOT="$ROOT/benchmarks/annotations/videomme_long_finegrained_v2_core270_20260822"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DOMAIN_SLUG="${1:?domain slug is required}"
THREADS="${ANNOTATION_THREADS:-6}"

: "${ANNOTATION_API_KEY:?ANNOTATION_API_KEY must be set}"
: "${ANNOTATION_BASE_URL:?ANNOTATION_BASE_URL must be set}"
: "${ANNOTATION_MODEL:?ANNOTATION_MODEL must be set}"

DOMAIN_RUN="$RUN_ROOT/domains/$DOMAIN_SLUG"
SOURCE="$RUN_ROOT/source_pool/$DOMAIN_SLUG.jsonl"
OLD_ACCEPTED="$ROOT/benchmarks/annotations/videomme_long_finegrained_balanced18_20260818/final_bundle_108/accepted_annotations.jsonl"
OLD_EVAL="$ROOT/benchmarks/annotations/videomme_long_finegrained_balanced18_20260818/final_bundle_108/eval.jsonl"
mkdir -p "$DOMAIN_RUN"

if [[ ! -s "$DOMAIN_RUN/selection.jsonl" ]]; then
  "$PYTHON_BIN" "$SCRIPTS/select_videomme_long.py" \
    --input "$SOURCE" --output-dir "$DOMAIN_RUN" --count 22 \
    --seed "videomme-v2-core270-selection-$DOMAIN_SLUG"
else
  echo "[resume] selection already complete"
fi

if [[ ! -f "$DOMAIN_RUN/storyboards/storyboard_run.json" ]]; then
  "$PYTHON_BIN" "$SCRIPTS/extract_storyboards.py" \
    --selection "$DOMAIN_RUN/selection.jsonl" \
    --output-dir "$DOMAIN_RUN/storyboards" --frames 72 \
    --sampling-method stratified_jittered \
    --sampling-seed "videomme-v2-core270-construction-$DOMAIN_SLUG"
else
  echo "[resume] storyboards already complete"
fi

if [[ ! -s "$DOMAIN_RUN/model_runs/sheet_summaries/summaries_compact.jsonl" ]]; then
  "$PYTHON_BIN" "$SCRIPTS/summarize_storyboards.py" \
    --selection "$DOMAIN_RUN/selection.jsonl" \
    --storyboard-root "$DOMAIN_RUN/storyboards" \
    --output-dir "$DOMAIN_RUN/model_runs/sheet_summaries" \
    --run-id "v2-core270-$DOMAIN_SLUG-sheet-summaries" \
    --model "$ANNOTATION_MODEL" --base-url "$ANNOTATION_BASE_URL" \
    --reasoning-effort xhigh --threads "$THREADS" --timeout 600 --retries 3 --resume

  "$PYTHON_BIN" "$SCRIPTS/compact_summaries.py" \
    --input "$DOMAIN_RUN/model_runs/sheet_summaries/summaries.jsonl" \
    --output "$DOMAIN_RUN/model_runs/sheet_summaries/summaries_compact.jsonl" \
    --manifest "$DOMAIN_RUN/model_runs/sheet_summaries/compaction_run.json"
else
  echo "[resume] summaries already complete"
fi

for focus in unlocalized_fact_retrieval event_order cross_window_count identity_tracking state_attribute_change temporal_boundary; do
  CANDIDATES="$DOMAIN_RUN/model_runs/candidates_$focus"
  EVIDENCE="$DOMAIN_RUN/evidence_$focus"
  VERIFIED="$DOMAIN_RUN/model_runs/verification_$focus"
  mkdir -p "$CANDIDATES" "$EVIDENCE" "$VERIFIED"

  if [[ -f "$VERIFIED/verification_run.json" ]]; then
    PASSED="$("$PYTHON_BIN" -c 'import json,sys; print(sum(json.loads(line).get("verification", {}).get("status") == "model_verified" for line in open(sys.argv[1]) if line.strip()))' "$VERIFIED/verified_candidates.jsonl")"
    echo "[resume] $focus already reviewed: passed=$PASSED"
    if (( PASSED < 12 )); then
      printf '%s\t%s\t%s\n' "$DOMAIN_SLUG" "$focus" "$PASSED" >> "$RUN_ROOT/first_pass_deficits.tsv"
    fi
    continue
  fi

  QUESTIONS_PER_VIDEO=1
  if [[ "$focus" == "cross_window_count" ]]; then
    QUESTIONS_PER_VIDEO=2
  fi

  "$PYTHON_BIN" "$SCRIPTS/generate_from_summaries.py" \
    --selection "$DOMAIN_RUN/selection.jsonl" \
    --summaries "$DOMAIN_RUN/model_runs/sheet_summaries/summaries_compact.jsonl" \
    --avoid-candidates "$OLD_ACCEPTED" --avoid-candidates "$OLD_EVAL" \
    --output-dir "$CANDIDATES" --run-id "v2-core270-$DOMAIN_SLUG-$focus" \
    --questions-per-video "$QUESTIONS_PER_VIDEO" --task-focus "$focus" \
    --model "$ANNOTATION_MODEL" --base-url "$ANNOTATION_BASE_URL" \
    --reasoning-effort xhigh --threads "$THREADS" --timeout 600 --retries 3 --resume

  "$PYTHON_BIN" "$SCRIPTS/canonicalize_event_order.py" \
    --input "$CANDIDATES/candidates.jsonl" \
    --output "$CANDIDATES/candidates_canonical.jsonl" \
    --manifest "$CANDIDATES/canonicalization_run.json" --skip-invalid \
    --rejected-output "$CANDIDATES/canonicalization_rejected.jsonl"

  "$PYTHON_BIN" "$SCRIPTS/extract_candidate_evidence.py" \
    --selection "$DOMAIN_RUN/selection.jsonl" \
    --candidates "$CANDIDATES/candidates_canonical.jsonl" \
    --output-dir "$EVIDENCE" || true

  "$PYTHON_BIN" "$SCRIPTS/validate_annotations.py" \
    --selection "$DOMAIN_RUN/selection.jsonl" \
    --annotations "$EVIDENCE/candidates_with_evidence.jsonl" \
    --artifact-root "$EVIDENCE" --report "$EVIDENCE/candidate_validation.json" \
    --stage candidate || true

  "$PYTHON_BIN" - "$EVIDENCE/candidates_with_evidence.jsonl" "$EVIDENCE/candidate_validation.json" "$EVIDENCE/candidates_valid.jsonl" <<'PY'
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
output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in kept))
print(json.dumps({"input": len(rows), "rejected": len(bad), "kept": len(kept)}))
PY

  "$PYTHON_BIN" "$SCRIPTS/verify_candidates.py" \
    --selection "$DOMAIN_RUN/selection.jsonl" \
    --candidates "$EVIDENCE/candidates_valid.jsonl" --artifact-root "$EVIDENCE" \
    --output-dir "$VERIFIED" --run-id "v2-core270-$DOMAIN_SLUG-$focus-verify" \
    --model "$ANNOTATION_MODEL" --base-url "$ANNOTATION_BASE_URL" \
    --reasoning-effort xhigh --threads "$THREADS" --timeout 600 --retries 3 --resume || true
done

touch "$DOMAIN_RUN/DOMAIN_WORKER_COMPLETE"
