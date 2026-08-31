#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/gpfs/users/i-xietianci/workspace/miniconda3/bin/python}"
DATA="${DATA:-${SCRIPT_DIR}/annotations/videomme_long_finegrained_balanced18_20260818/final_bundle_108/eval.jsonl}"
VIDEOS_ROOT="${VIDEOS_ROOT:-/gpfs/shared_data/chenli/bench_for_video_agent/videomme/data}"
CONFIG="${CONFIG:-${SCRIPT_DIR}/video_understanding_agent_gpt56_finegrained_alltools_ocr_noledger_xhigh.yaml}"
RESULTS_DIR="${RESULTS_DIR:-${SCRIPT_DIR}/results/gpt56_sol_xhigh_new_harness_108_20260820}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-/gpfs/shared_data/qiji/nex-vlm/xietianci/videounderstand/nexvideoagent_artifacts}"
THREADS="${THREADS:-1}"
NO_JUDGE="${NO_JUDGE:-0}"
RUN_NAME="${RUN_NAME:-gpt56_sol_xhigh_new_harness_alltools_noledger_108}"
MAX_ROUNDS="${MAX_ROUNDS:-3}"
HARNESS_BUDGET_PROFILE="${HARNESS_BUDGET_PROFILE:-balanced}"
LLM_RETRY_ATTEMPTS="${LLM_RETRY_ATTEMPTS:-2}"
AGENT_ERROR_RETRIES="${AGENT_ERROR_RETRIES:-0}"
HARNESS_NO_FORCED_TOOL_CHOICE="${HARNESS_NO_FORCED_TOOL_CHOICE:-0}"
PREFLIGHT_TIMEOUT="${PREFLIGHT_TIMEOUT:-60}"
SKIP_PREFLIGHT="${SKIP_PREFLIGHT:-0}"

EVAL_JUDGE_ARGS=()
if [[ "$NO_JUDGE" == "1" ]]; then
  EVAL_JUDGE_ARGS+=(--no_judge)
fi

HARNESS_COMPAT_ARGS=()
if [[ "$HARNESS_NO_FORCED_TOOL_CHOICE" == "1" ]]; then
  HARNESS_COMPAT_ARGS+=(--harness_no_forced_tool_choice)
fi

: "${LLM_API_KEY:?LLM_API_KEY must be set}"
export LLM_BASE_URL="${LLM_BASE_URL:-https://northgate.xiaobei.top/v1}"
export LLM_MODEL="${LLM_MODEL:-gpt-5.6-sol}"
export LLM_TEMPERATURE="${LLM_TEMPERATURE:-0.1}"

mkdir -p "$RESULTS_DIR" "$ARTIFACT_ROOT"
RUN_LOG="$RESULTS_DIR/run.log"
exec > >(tee -a "$RUN_LOG") 2>&1

if [[ ! -f "$DATA" ]]; then
  echo "Missing benchmark input: $DATA" >&2
  exit 1
fi

health_ok() {
  local base_url="${1%/sse}"
  curl -fsS --max-time 10 "${base_url}/health" >/dev/null 2>&1
}

if [[ -n "${VISION_MCP_URL:-}" ]] && health_ok "$VISION_MCP_URL"; then
  echo "Using existing healthy Vision MCP service."
else
  ENDPOINT_FILE="$RESULTS_DIR/vision_mcp_endpoint.env"
  ENDPOINT_MTIME_BEFORE="$(stat -c %Y "$ENDPOINT_FILE" 2>/dev/null || echo 0)"
  export JOB_NAME="${OCR_JOB_NAME:-nex-video-agent-ocr-gpt56-new-harness-nokill-$(date -u +%Y%m%d-%H%M%S)}"
  export MCP_ENDPOINT_FILE="$ENDPOINT_FILE"
  export VIDEO_OCR_RESULTS_DIR="${VIDEO_OCR_RESULTS_DIR:-/gpfs/shared_data/chenli/mcp_outputs/video_ocr_frames_gpt56_new_harness_20260820}"
  export GPU_NUMS="${GPU_NUMS:-1}"

  echo "Submitting reliable OCR MCP service: $JOB_NAME"
  "$SCRIPT_DIR/vision_expert_models_mcp/run_reliable_ocr_mcp.sh"

  deadline=$((SECONDS + 1800))
  while (( SECONDS < deadline )); do
    if [[ -f "$ENDPOINT_FILE" ]]; then
      endpoint_mtime="$(stat -c %Y "$ENDPOINT_FILE" 2>/dev/null || echo 0)"
      if (( endpoint_mtime > ENDPOINT_MTIME_BEFORE )); then
        # shellcheck disable=SC1090
        source "$ENDPOINT_FILE"
        candidate_url="${MCP_URL:-}"
        if [[ -n "$candidate_url" ]] && health_ok "$candidate_url"; then
          export VISION_MCP_URL="${candidate_url%/}/sse"
          echo "Vision MCP is healthy."
          break
        fi
      fi
    fi
    sleep 10
  done

  if [[ -z "${VISION_MCP_URL:-}" ]] || ! health_ok "$VISION_MCP_URL"; then
    echo "Vision MCP did not become healthy within 1800 seconds." >&2
    exit 1
  fi
fi

mcp_authority="${VISION_MCP_URL#*://}"
mcp_hostport="${mcp_authority%%/*}"
mcp_host="${mcp_hostport%%:*}"
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}${mcp_host}"
export no_proxy="${no_proxy:+${no_proxy},}${mcp_host}"

OUT="$RESULTS_DIR/preds.jsonl"
RAW_OUT="$RESULTS_DIR/raw.jsonl"
TRACE_OUT="$RESULTS_DIR/traces.jsonl"
SUMMARY_OUT="$RESULTS_DIR/summary.json"
EXP_LOG="$RESULTS_DIR/experiment_log.jsonl"

if [[ "$SKIP_PREFLIGHT" == "1" ]]; then
  echo "Skipping per-run preflight; shared OCR endpoint was validated by the launcher."
else
  "$PYTHON_BIN" "$SCRIPT_DIR/validate_alltools_agent.py" \
    --config "$CONFIG" \
    --mcp-url "$VISION_MCP_URL" \
    --timeout "$PREFLIGHT_TIMEOUT" \
    --allow-no-ledger \
    --smoke-ocr "$SCRIPT_DIR/vision_expert_models_mcp/ocr_smoke_known.png"
fi

"$PYTHON_BIN" "$SCRIPT_DIR/run_eval_until_complete.py" \
  --data "$DATA" \
  --out "$OUT" \
  --summary_out "$SUMMARY_OUT" \
  --max_rounds "$MAX_ROUNDS" \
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
  --run_name "$RUN_NAME" \
  --resume \
  --threads "$THREADS" \
  --temperature "$LLM_TEMPERATURE" \
  --max_attempts_other 1 \
  --retry_on_agent_error "$AGENT_ERROR_RETRIES" \
  --min_agent_error_retries "$AGENT_ERROR_RETRIES" \
  --process_max_try 1 \
  --skip_agent_errors \
  --artifact_mode path \
  --artifact_root "$ARTIFACT_ROOT" \
  --harness_control \
  --harness_tool_retries 2 \
  --harness_retry_backoff_sec 0.5 \
  --harness_budget_profile "$HARNESS_BUDGET_PROFILE" \
  --harness_max_model_calls "${HARNESS_MAX_MODEL_CALLS:-14}" \
  --harness_max_tool_calls "${HARNESS_MAX_TOOL_CALLS:-36}" \
  --harness_max_watch_clip_calls "${HARNESS_MAX_WATCH_CLIP_CALLS:-20}" \
  --harness_max_subagent_calls "${HARNESS_MAX_SUBAGENT_CALLS:-1}" \
  --harness_max_run_seconds "${HARNESS_MAX_RUN_SECONDS:-1800}" \
  --harness_final_answer_reserve_sec "${HARNESS_FINAL_ANSWER_RESERVE_SEC:-90}" \
  --harness_default_tool_start_guard_sec "${HARNESS_DEFAULT_TOOL_START_GUARD_SEC:-30}" \
  --harness_evidence_saturation "${HARNESS_EVIDENCE_SATURATION:-4}" \
  --harness_max_timeline_sample_frames "${HARNESS_MAX_TIMELINE_SAMPLE_FRAMES:-720}" \
  --harness_max_scratch_read_lines "${HARNESS_MAX_SCRATCH_READ_LINES:-200}" \
  --harness_global_glance_frames "${HARNESS_GLOBAL_GLANCE_FRAMES:-0}" \
  --harness_event_order_glance_frames "${HARNESS_EVENT_ORDER_GLANCE_FRAMES:-32}" \
  --partial_trace_dir "$RESULTS_DIR/partial_traces" \
  --llm_retry_attempts "$LLM_RETRY_ATTEMPTS" \
  --llm_client_max_retries 0 \
  --llm_timeout_sec "${LLM_TIMEOUT_SEC:-300}" \
  "${HARNESS_COMPAT_ARGS[@]}" \
  "${EVAL_JUDGE_ARGS[@]}"

echo "GPT-5.6-Sol xhigh new-harness evaluation complete: $RESULTS_DIR"
