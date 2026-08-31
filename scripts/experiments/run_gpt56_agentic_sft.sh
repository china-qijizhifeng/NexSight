#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/gpfs/users/i-xietianci/workspace/miniconda3/bin/python}"
RUN_ROOT="${RUN_ROOT:-${SCRIPT_DIR}/annotations/videomme_long_finegrained_sftpilot_chat_20260813}"
DATA="${DATA:-${RUN_ROOT}/dataset_bundle_accepted19/eval.jsonl}"
VIDEOS_ROOT="${VIDEOS_ROOT:-/gpfs/shared_data/chenli/bench_for_video_agent/videomme/data}"
CONFIG="${CONFIG:-${SCRIPT_DIR}/video_understanding_agent_gpt56_finegrained_alltools_xhigh.yaml}"
RESULTS_DIR="${RESULTS_DIR:-${RUN_ROOT}/sft/agentic_teacher_run_gpt56sol_xhigh}"
SFT_DIR="${SFT_DIR:-${RUN_ROOT}/sft}"

: "${LLM_API_KEY:?LLM_API_KEY must be set}"
: "${LLM_BASE_URL:?LLM_BASE_URL must be set}"
: "${VISION_MCP_URL:?VISION_MCP_URL must be set and end in /sse}"
: "${LLM_MODEL:=gpt-5.6-sol}"
: "${LLM_TEMPERATURE:=0.1}"
: "${THREADS:=5}"
export LLM_MODEL LLM_TEMPERATURE

if [[ ! -f "$DATA" ]]; then
  echo "Accepted dataset bundle is not ready: $DATA" >&2
  exit 1
fi
if [[ ! "$VISION_MCP_URL" =~ /sse/?$ ]]; then
  echo "VISION_MCP_URL must end in /sse: $VISION_MCP_URL" >&2
  exit 1
fi

mkdir -p "$RESULTS_DIR" "$SFT_DIR"
OUT="$RESULTS_DIR/preds.jsonl"
RAW_OUT="$RESULTS_DIR/raw.jsonl"
TRACE_OUT="$RESULTS_DIR/traces.jsonl"
SUMMARY_OUT="$RESULTS_DIR/summary.json"
EXP_LOG="$RESULTS_DIR/experiment_log.jsonl"

"$PYTHON_BIN" "$SCRIPT_DIR/validate_alltools_agent.py" \
  --config "$CONFIG" \
  --mcp-url "$VISION_MCP_URL" \
  --timeout 60 \
  --smoke-ocr "$SCRIPT_DIR/vision_expert_models_mcp/ocr_smoke_known.png"

"$PYTHON_BIN" "$SCRIPT_DIR/run_eval_until_complete.py" \
  --data "$DATA" \
  --out "$OUT" \
  --summary_out "$SUMMARY_OUT" \
  --max_rounds 8 \
  --sleep_seconds 15 \
  --eval_script "$SCRIPT_DIR/eval_traffic_open_qa.py" \
  -- \
  --data "$DATA" \
  --videos_root "$VIDEOS_ROOT" \
  --config "$CONFIG" \
  --out "$OUT" \
  --raw_out "$RAW_OUT" \
  --trace_out "$TRACE_OUT" \
  --summary_out "$SUMMARY_OUT" \
  --exp_log "$EXP_LOG" \
  --run_name gpt56sol_xhigh_accepted_sft_teacher \
  --resume \
  --threads "$THREADS" \
  --no_judge \
  --temperature "$LLM_TEMPERATURE" \
  --max_attempts_other 1 \
  --retry_on_agent_error 1 \
  --min_agent_error_retries 1 \
  --skip_agent_errors

"$PYTHON_BIN" "$SCRIPT_DIR/convert_agent_traces_to_step_training.py" \
  --run-dir "$RESULTS_DIR" \
  --output "$SFT_DIR/agentic_step_sft.jsonl" \
  --images-dir "$SFT_DIR/agentic_step_sft_images" \
  --manifest "$SFT_DIR/agentic_step_sft.manifest.jsonl" \
  --reject-tool-errors \
  --require-final-answer \
  --overwrite

echo "Agentic SFT ready: $SFT_DIR/agentic_step_sft.jsonl"
