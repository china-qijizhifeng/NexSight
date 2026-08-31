#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/gpfs/users/i-xietianci/workspace/miniconda3/bin/python}"
TMUX_BIN="${TMUX_BIN:-/usr/bin/tmux}"
DATA="${DATA:-${SCRIPT_DIR}/annotations/videomme_long_finegrained_v2_core270_naturalized_20260824/final_bundle_270/eval.jsonl}"
VIDEOS_ROOT="${VIDEOS_ROOT:-/gpfs/shared_data/chenli/bench_for_video_agent/videomme/data}"
WRAPPER="${WRAPPER:-${SCRIPT_DIR}/run_gpt56_sol_new_harness_108.sh}"
GPT_CONFIG="${GPT_CONFIG:-${SCRIPT_DIR}/video_understanding_agent_gpt56_finegrained_alltools_ocr_noledger_xhigh.yaml}"
DS_CONFIG="${DS_CONFIG:-${SCRIPT_DIR}/video_understanding_agent_deepseek_v4_finegrained_alltools_ocr_noledger_xhigh.yaml}"

now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
tmux_cmd() { env -u LD_LIBRARY_PATH TERMINFO=/lib/terminfo "$TMUX_BIN" "$@"; }

if [[ "${1:-}" == "--keepalive" ]]; then
  : "${OCR_ENDPOINT_FILE:?OCR_ENDPOINT_FILE is required}"
  : "${KEEPALIVE_LOG:?KEEPALIVE_LOG is required}"
  interval="${KEEPALIVE_INTERVAL_SEC:-1800}"
  while true; do
    sleep "$interval"
    # shellcheck disable=SC1090
    source "$OCR_ENDPOINT_FILE"
    url="${MCP_URL%/}/sse"
    echo "[$(now)] OCR keepalive start" >> "$KEEPALIVE_LOG"
    LLM_BASE_URL=http://127.0.0.1/v1 \
    LLM_API_KEY=preflight-not-used \
    LLM_MODEL=gpt-5.6-sol \
    LLM_TEMPERATURE=0.1 \
      "$PYTHON_BIN" "$SCRIPT_DIR/validate_alltools_agent.py" \
        --config "$GPT_CONFIG" \
        --mcp-url "$url" \
        --timeout 600 \
        --allow-no-ledger \
        --smoke-ocr "$SCRIPT_DIR/vision_expert_models_mcp/ocr_smoke_known.png" \
        >> "$KEEPALIVE_LOG" 2>&1 || true
    echo "[$(now)] OCR keepalive end" >> "$KEEPALIVE_LOG"
  done
fi

: "${DS_API_KEY:?DS_API_KEY must be provided through tmux environment}"
: "${SOL_API_KEY:?SOL_API_KEY must be provided through tmux environment}"
: "${LUNA_API_KEY:?LUNA_API_KEY must be provided through tmux environment}"

DEPLOY_TAG="${DEPLOY_TAG:-$(date -u +%Y%m%d-%H%M%S)}"
OCR_RESULT_DIR="${SCRIPT_DIR}/results/ocr_nat270_restart_nokill_${DEPLOY_TAG}"
OCR_ENDPOINT_FILE="${OCR_RESULT_DIR}/vision_mcp_endpoint.env"
DEPLOY_LOG="${OCR_RESULT_DIR}/deploy.log"
KEEPALIVE_LOG="${OCR_RESULT_DIR}/keepalive.log"
JOB_NAME="nex-video-agent-ocr-nat270-restart-nokill-${DEPLOY_TAG}"
mkdir -p "$OCR_RESULT_DIR"

export JOB_NAME
export MCP_ENDPOINT_FILE="$OCR_ENDPOINT_FILE"
export VIDEO_OCR_RESULTS_DIR="/gpfs/shared_data/chenli/mcp_outputs/video_ocr_frames_nat270_restart_${DEPLOY_TAG}"
export GPU_NUMS=1

echo "[$(now)] Submitting replacement OCR service: $JOB_NAME" | tee -a "$DEPLOY_LOG"
"$SCRIPT_DIR/vision_expert_models_mcp/run_reliable_ocr_mcp.sh" 2>&1 | tee -a "$DEPLOY_LOG"

deadline=$((SECONDS + 1800))
MCP_URL=""
while (( SECONDS < deadline )); do
  if [[ -f "$OCR_ENDPOINT_FILE" ]]; then
    # shellcheck disable=SC1090
    source "$OCR_ENDPOINT_FILE"
    if [[ -n "${MCP_URL:-}" ]] && curl --noproxy '*' -fsS --max-time 10 "${MCP_URL%/}/health" >/dev/null 2>&1; then
      break
    fi
  fi
  sleep 10
done
if [[ -z "${MCP_URL:-}" ]] || ! curl --noproxy '*' -fsS --max-time 10 "${MCP_URL%/}/health" >/dev/null 2>&1; then
  echo "[$(now)] Replacement OCR service did not become healthy." | tee -a "$DEPLOY_LOG" >&2
  exit 1
fi
VISION_MCP_URL="${MCP_URL%/}/sse"
echo "[$(now)] Replacement OCR health passed: ${MCP_URL%/}/health" | tee -a "$DEPLOY_LOG"

LLM_BASE_URL=http://127.0.0.1/v1 \
LLM_API_KEY=preflight-not-used \
LLM_MODEL=gpt-5.6-sol \
LLM_TEMPERATURE=0.1 \
  "$PYTHON_BIN" "$SCRIPT_DIR/validate_alltools_agent.py" \
    --config "$GPT_CONFIG" \
    --mcp-url "$VISION_MCP_URL" \
    --timeout 600 \
    --allow-no-ledger \
    --smoke-ocr "$SCRIPT_DIR/vision_expert_models_mcp/ocr_smoke_known.png" \
    2>&1 | tee -a "$DEPLOY_LOG"
echo "[$(now)] Replacement OCR smoke test passed." | tee -a "$DEPLOY_LOG"

old_keepalive="nva_ocr_dsv4_keepalive_30m_nokill"
if tmux_cmd has-session -t "$old_keepalive" 2>/dev/null; then
  tmux_cmd kill-session -t "$old_keepalive"
fi
new_keepalive="nva_ocr_nat270_restart_keepalive_30m_nokill"
if tmux_cmd has-session -t "$new_keepalive" 2>/dev/null; then
  tmux_cmd kill-session -t "$new_keepalive"
fi
tmux_cmd new-session -d -s "$new_keepalive" -n bootstrap
tmux_cmd set-environment -t "$new_keepalive" OCR_ENDPOINT_FILE "$OCR_ENDPOINT_FILE"
tmux_cmd set-environment -t "$new_keepalive" KEEPALIVE_LOG "$KEEPALIVE_LOG"
tmux_cmd set-environment -t "$new_keepalive" KEEPALIVE_INTERVAL_SEC "1800"
tmux_cmd new-window -t "$new_keepalive" -n keepalive -c "$SCRIPT_DIR" "bash '$0' --keepalive"
tmux_cmd kill-window -t "${new_keepalive}:bootstrap"

echo "[$(now)] New 30-minute OCR keepalive started." | tee -a "$DEPLOY_LOG"

launch_run() {
  local session="$1" model="$2" api_key="$3" config="$4" result_dir="$5" artifact_root="$6" run_name="$7" no_forced="$8"
  if tmux_cmd has-session -t "$session" 2>/dev/null; then
    tmux_cmd kill-session -t "$session"
  fi
  mkdir -p "$result_dir" "$artifact_root"
  tmux_cmd new-session -d -s "$session" -n bootstrap
  tmux_cmd set-environment -t "$session" LLM_API_KEY "$api_key"
  tmux_cmd set-environment -t "$session" LLM_BASE_URL "https://northgate.xiaobei.top/v1"
  tmux_cmd set-environment -t "$session" LLM_MODEL "$model"
  tmux_cmd set-environment -t "$session" LLM_TEMPERATURE "0.1"
  tmux_cmd set-environment -t "$session" DATA "$DATA"
  tmux_cmd set-environment -t "$session" VIDEOS_ROOT "$VIDEOS_ROOT"
  tmux_cmd set-environment -t "$session" CONFIG "$config"
  tmux_cmd set-environment -t "$session" RESULTS_DIR "$result_dir"
  tmux_cmd set-environment -t "$session" ARTIFACT_ROOT "$artifact_root"
  tmux_cmd set-environment -t "$session" RUN_NAME "$run_name"
  tmux_cmd set-environment -t "$session" VISION_MCP_URL "$VISION_MCP_URL"
  tmux_cmd set-environment -t "$session" THREADS "5"
  tmux_cmd set-environment -t "$session" NO_JUDGE "1"
  tmux_cmd set-environment -t "$session" MAX_ROUNDS "3"
  tmux_cmd set-environment -t "$session" HARNESS_BUDGET_PROFILE "quality"
  tmux_cmd set-environment -t "$session" HARNESS_MAX_MODEL_CALLS "14"
  tmux_cmd set-environment -t "$session" HARNESS_MAX_TOOL_CALLS "36"
  tmux_cmd set-environment -t "$session" HARNESS_MAX_WATCH_CLIP_CALLS "24"
  tmux_cmd set-environment -t "$session" HARNESS_MAX_SUBAGENT_CALLS "1"
  tmux_cmd set-environment -t "$session" HARNESS_MAX_RUN_SECONDS "1800"
  tmux_cmd set-environment -t "$session" HARNESS_FINAL_ANSWER_RESERVE_SEC "90"
  tmux_cmd set-environment -t "$session" HARNESS_DEFAULT_TOOL_START_GUARD_SEC "30"
  tmux_cmd set-environment -t "$session" HARNESS_EVIDENCE_SATURATION "4"
  tmux_cmd set-environment -t "$session" HARNESS_MAX_TIMELINE_SAMPLE_FRAMES "720"
  tmux_cmd set-environment -t "$session" HARNESS_MAX_SCRATCH_READ_LINES "200"
  tmux_cmd set-environment -t "$session" HARNESS_EVENT_ORDER_GLANCE_FRAMES "32"
  tmux_cmd set-environment -t "$session" LLM_RETRY_ATTEMPTS "2"
  tmux_cmd set-environment -t "$session" LLM_TIMEOUT_SEC "600"
  tmux_cmd set-environment -t "$session" AGENT_ERROR_RETRIES "0"
  tmux_cmd set-environment -t "$session" HARNESS_NO_FORCED_TOOL_CHOICE "$no_forced"
  tmux_cmd set-environment -t "$session" SKIP_PREFLIGHT "1"
  tmux_cmd new-window -t "$session" -n run -c "$SCRIPT_DIR" "bash '$WRAPPER'"
  tmux_cmd kill-window -t "${session}:bootstrap"
  echo "[$(now)] Resumed $model in $session" | tee -a "$DEPLOY_LOG"
}

launch_run \
  "nva_nat270_dsv4_agent_harness_ocr_quality_fixed_c5_20260827" \
  "deepseek-v4-flash-vision-exp" "$DS_API_KEY" "$DS_CONFIG" \
  "${SCRIPT_DIR}/results/natural270_deepseek_v4_flash_vision_exp_agent_harness_ocr_quality_fixed_c5_20260827" \
  "/gpfs/shared_data/qiji/nex-vlm/xietianci/videounderstand/nexvideoagent_artifacts_dsv4_nat270" \
  "natural270_dsv4_agent_harness_ocr_quality_fixed_c5" "1"

launch_run \
  "nva_nat270_gpt56sol_agent_harness_ocr_quality_c5_after_dsv4" \
  "gpt-5.6-sol" "$SOL_API_KEY" "$GPT_CONFIG" \
  "${SCRIPT_DIR}/results/natural270_gpt56_sol_xhigh_agent_harness_ocr_quality_c5_20260827" \
  "/gpfs/shared_data/qiji/nex-vlm/xietianci/videounderstand/nexvideoagent_artifacts_gpt56_sol_nat270" \
  "natural270_gpt56_sol_xhigh_agent_harness_ocr_quality_c5" "0"

launch_run \
  "nva_nat270_gpt56luna_agent_harness_ocr_quality_c5_after_dsv4" \
  "gpt-5.6-luna" "$LUNA_API_KEY" "$GPT_CONFIG" \
  "${SCRIPT_DIR}/results/natural270_gpt56_luna_xhigh_agent_harness_ocr_quality_c5_20260827" \
  "/gpfs/shared_data/qiji/nex-vlm/xietianci/videounderstand/nexvideoagent_artifacts_gpt56_luna_nat270" \
  "natural270_gpt56_luna_xhigh_agent_harness_ocr_quality_c5" "0"

echo "[$(now)] All three Harness runs resumed on replacement OCR endpoint." | tee -a "$DEPLOY_LOG"
