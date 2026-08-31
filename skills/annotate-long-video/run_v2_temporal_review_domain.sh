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
REFINE="$DOMAIN_RUN/temporal_refinement"
INPUT="$REFINE/evidence/candidates_with_evidence.jsonl"
OUTPUT="$REFINE/verification"

if [[ ! -s "$INPUT" ]]; then
  echo "Missing temporal refinement evidence: $INPUT" >&2
  exit 1
fi

VERIFY_STATUS=0
"$PYTHON_BIN" "$SCRIPTS/verify_candidates.py" \
  --selection "$DOMAIN_RUN/selection.jsonl" \
  --candidates "$INPUT" --artifact-root "$REFINE/evidence" \
  --output-dir "$OUTPUT" \
  --run-id "v2-core270-$DOMAIN_SLUG-temporal-refinement-v2" \
  --model "$ANNOTATION_MODEL" --base-url "$ANNOTATION_BASE_URL" \
  --reasoning-effort xhigh --threads "$THREADS" --timeout 600 --retries 3 \
  --resume || VERIFY_STATUS=$?

if [[ ! -s "$OUTPUT/verified_candidates.jsonl" ]]; then
  echo "Verification produced no candidate output (status=$VERIFY_STATUS)" >&2
  exit 1
fi

"$PYTHON_BIN" "$SCRIPTS/reconcile_blind_answers.py" \
  --input "$OUTPUT/verified_candidates.jsonl" \
  --output "$OUTPUT/reconciled_candidates.jsonl" \
  --report "$OUTPUT/reconciliation_report.json"

touch "$REFINE/TEMPORAL_REVIEW_V2_COMPLETE"
