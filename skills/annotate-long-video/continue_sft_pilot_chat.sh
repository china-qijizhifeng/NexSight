#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SKILL="$ROOT/skills/annotate-long-video"
SCRIPT_DIR="$SKILL/scripts"
RUN="$ROOT/benchmarks/annotations/videomme_long_finegrained_sftpilot_chat_20260813"
OLD_ACCEPTED="$ROOT/benchmarks/annotations/videomme_long_finegrained_v1/accepted_final/accepted_annotations.jsonl"
OLD_EVAL="$ROOT/benchmarks/annotations/videomme_long_finegrained_v1/dataset_bundle/eval.jsonl"
PYTHON_BIN="${PYTHON_BIN:-python3}"

: "${ANNOTATION_API_KEY:?ANNOTATION_API_KEY must be set}"
: "${ANNOTATION_BASE_URL:?ANNOTATION_BASE_URL must be set}"
: "${ANNOTATION_MODEL:?ANNOTATION_MODEL must be set}"

verified_inputs=()
artifact_roots=()
avoid_inputs=(--avoid-candidates "$OLD_ACCEPTED" --avoid-candidates "$OLD_EVAL")

register_round() {
  local round="$1"
  local candidates="$RUN/model_runs/blind_verification_${round}/verified_candidates.jsonl"
  local artifacts="$RUN/evidence_${round}"
  if [[ -f "$candidates" ]]; then
    verified_inputs+=(--input "${round}=${candidates}")
    artifact_roots+=(--artifact-root "${round}=${artifacts}")
  fi
  local canonical="$RUN/model_runs/candidates_${round}/candidates_canonical.jsonl"
  if [[ -f "$canonical" ]]; then
    avoid_inputs+=(--avoid-candidates "$canonical")
  fi
}

register_round primary
register_round replacement01
for existing_round_number in 2 3 4 5 6; do
  existing_round="replacement$(printf '%02d' "$existing_round_number")"
  if [[ -f "$RUN/model_runs/blind_verification_${existing_round}/verified_candidates.jsonl" ]]; then
    register_round "$existing_round"
  fi
done

shortage_video_ids() {
  "$PYTHON_BIN" - "$RUN/selection.jsonl" "${verified_inputs[@]}" <<'PY'
import json
import re
import sys
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

selection = Path(sys.argv[1])
args = sys.argv[2:]
paths = []
for index, value in enumerate(args):
    if value == "--input" and index + 1 < len(args):
        paths.append(Path(args[index + 1].split("=", 1)[1]))

def records(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)

def normalize(value):
    return " ".join(re.findall(r"[a-z0-9]+", str(value).lower()))

grouped = defaultdict(list)
for path in paths:
    for row in records(path):
        if (row.get("verification") or {}).get("status") != "model_verified":
            continue
        video_id = str(row["video_id"])
        question = normalize(row.get("question") or "")
        if any(SequenceMatcher(None, question, previous).ratio() >= 0.85 for previous in grouped[video_id]):
            continue
        grouped[video_id].append(question)

selected = [str(row["video_id"]) for row in records(selection)]
print(",".join(video_id for video_id in selected if len(grouped[video_id]) < 2))
PY
}

run_candidate_round() {
  local round="$1"
  local video_ids="$2"
  local output_dir="$RUN/model_runs/candidates_${round}"
  local evidence_dir="$RUN/evidence_${round}"
  local verify_dir="$RUN/model_runs/blind_verification_${round}"
  mkdir -p "$output_dir" "$evidence_dir" "$verify_dir"

  echo "[candidate:${round}] generate for ${video_ids}"
  "$PYTHON_BIN" "$SCRIPT_DIR/generate_from_summaries.py" \
    --selection "$RUN/selection.jsonl" \
    --summaries "$RUN/model_runs/sheet_summaries/summaries_compact.jsonl" \
    "${avoid_inputs[@]}" \
    --output-dir "$output_dir" \
    --run-id "candidates-${round}-gpt56sol-xhigh" \
    --questions-per-video 3 \
    --video-ids "$video_ids" \
    --model "$ANNOTATION_MODEL" \
    --base-url "$ANNOTATION_BASE_URL" \
    --reasoning-effort xhigh \
    --threads 10 \
    --timeout 300 \
    --retries 2 \
    --resume

  "$PYTHON_BIN" "$SCRIPT_DIR/canonicalize_event_order.py" \
    --input "$output_dir/candidates.jsonl" \
    --output "$output_dir/candidates_canonical.jsonl" \
    --manifest "$output_dir/canonicalization_run.json"

  "$PYTHON_BIN" "$SCRIPT_DIR/extract_candidate_evidence.py" \
    --selection "$RUN/selection.jsonl" \
    --candidates "$output_dir/candidates_canonical.jsonl" \
    --output-dir "$evidence_dir"

  "$PYTHON_BIN" "$SCRIPT_DIR/validate_annotations.py" \
    --selection "$RUN/selection.jsonl" \
    --annotations "$evidence_dir/candidates_with_evidence.jsonl" \
    --artifact-root "$evidence_dir" \
    --report "$evidence_dir/candidate_validation.json" \
    --stage candidate || true

  "$PYTHON_BIN" - "$evidence_dir/candidates_with_evidence.jsonl" "$evidence_dir/candidate_validation.json" "$evidence_dir/candidates_valid.jsonl" <<'PY'
import json
import sys
from pathlib import Path

source, report_path, output = map(Path, sys.argv[1:])
report = json.loads(report_path.read_text())
rejected = {
    str(item.get("item_id"))
    for item in report.get("items", [])
    if any(issue.get("level") == "error" for issue in item.get("issues", []))
}
rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
kept = [row for row in rows if str(row.get("annotation_id") or row.get("candidate_id") or "") not in rejected]
output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in kept))
print(json.dumps({"input": len(rows), "rejected": len(rejected), "kept": len(kept)}))
PY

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

assembled=0
for round_number in 2 3 4 5 6; do
  round="replacement$(printf '%02d' "$round_number")"
  if [[ -f "$RUN/model_runs/blind_verification_${round}/verified_candidates.jsonl" ]]; then
    continue
  fi
  video_ids="$(shortage_video_ids)"
  if [[ -z "$video_ids" ]]; then
    assembled=1
    break
  fi
  run_candidate_round "$round" "$video_ids"
  register_round "$round"
done

video_ids="$(shortage_video_ids)"
if [[ -n "$video_ids" ]]; then
  echo "Still below model-verified target after replacement rounds: $video_ids" >&2
  exit 1
fi

echo "[assembly] assembling exact 2-per-video model-verified pool"
"$PYTHON_BIN" "$SCRIPT_DIR/assemble_verified_candidates.py" \
  --selection "$RUN/selection.jsonl" \
  "${verified_inputs[@]}" \
  "${artifact_roots[@]}" \
  --output-dir "$RUN/final_review_pool" \
  --expected-videos 20 \
  --items-per-video 2

"$PYTHON_BIN" "$SCRIPT_DIR/prepare_blind_review.py" \
  --selection "$RUN/selection.jsonl" \
  --candidates "$RUN/final_review_pool/model_verified_candidates.jsonl" \
  --artifact-root "$RUN/final_review_pool" \
  --output-dir "$RUN/blind_visual_review"

"$PYTHON_BIN" "$SCRIPT_DIR/render_blind_review_montages.py" \
  --queue "$RUN/blind_visual_review/blind_review_queue.jsonl" \
  --output-dir "$RUN/blind_visual_review/montages"

"$PYTHON_BIN" "$SCRIPT_DIR/validate_annotations.py" \
  --selection "$RUN/selection.jsonl" \
  --annotations "$RUN/final_review_pool/model_verified_candidates.jsonl" \
  --artifact-root "$RUN/final_review_pool" \
  --report "$RUN/final_review_pool/model_verified_validation.json" \
  --stage candidate \
  --expected-videos 20 \
  --min-items-per-video 2

echo "Blind review queue ready: $RUN/blind_visual_review/blind_review_queue.jsonl"
