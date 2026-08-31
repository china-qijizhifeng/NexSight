#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPTS="$ROOT/skills/annotate-long-video/scripts"
RUN_ROOT="$ROOT/benchmarks/annotations/videomme_long_finegrained_v2_core270_20260822"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DOMAIN_SLUG="${1:?domain slug is required}"
THREADS="${ANNOTATION_THREADS:-6}"

: "${ANNOTATION_API_KEY:?ANNOTATION_API_KEY must be set}"
: "${ANNOTATION_BASE_URL:?ANNOTATION_BASE_URL must be set}"
: "${ANNOTATION_MODEL:?ANNOTATION_MODEL must be set}"

DOMAIN_RUN="$RUN_ROOT/domains/$DOMAIN_SLUG"
SOURCE="$DOMAIN_RUN/model_runs/verification_temporal_boundary/verified_candidates.jsonl"
REFINE="$DOMAIN_RUN/temporal_refinement"
mkdir -p "$REFINE"

"$PYTHON_BIN" "$SCRIPTS/prepare_temporal_refinement.py" \
  --selection "$DOMAIN_RUN/selection.jsonl" --input "$SOURCE" \
  --output "$REFINE/candidates.jsonl"

"$PYTHON_BIN" "$SCRIPTS/extract_candidate_evidence.py" \
  --selection "$DOMAIN_RUN/selection.jsonl" \
  --candidates "$REFINE/candidates.jsonl" --output-dir "$REFINE/evidence" \
  --frames-per-evidence 64 --columns 8 --padding-sec 0 \
  --minimum-window-sec 16 || true

"$PYTHON_BIN" "$SCRIPTS/verify_candidates.py" \
  --selection "$DOMAIN_RUN/selection.jsonl" \
  --candidates "$REFINE/evidence/candidates_with_evidence.jsonl" \
  --artifact-root "$REFINE/evidence" --output-dir "$REFINE/verification" \
  --run-id "v2-core270-$DOMAIN_SLUG-temporal-refinement-v1" \
  --model "$ANNOTATION_MODEL" --base-url "$ANNOTATION_BASE_URL" \
  --reasoning-effort xhigh --threads "$THREADS" --timeout 600 --retries 3 --resume || true

"$PYTHON_BIN" "$SCRIPTS/reconcile_blind_answers.py" \
  --input "$REFINE/verification/verified_candidates.jsonl" \
  --output "$REFINE/verification/reconciled_candidates.jsonl" \
  --report "$REFINE/verification/reconciliation_report.json"

touch "$REFINE/TEMPORAL_REFINEMENT_COMPLETE"
