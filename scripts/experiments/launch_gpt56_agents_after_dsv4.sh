#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WAIT_SESSION="${WAIT_SESSION:-nva_nat270_dsv4_agent_harness_ocr_quality_fixed_c5_20260827}"
DATA="${DATA:-${SCRIPT_DIR}/annotations/videomme_long_finegrained_v2_core270_naturalized_20260824/final_bundle_270/eval.jsonl}"
VIDEOS_ROOT="${VIDEOS_ROOT:-/gpfs/shared_data/chenli/bench_for_video_agent/videomme/data}"
CONFIG="${CONFIG:-${SCRIPT_DIR}/video_understanding_agent_gpt56_finegrained_alltools_ocr_noledger_xhigh.yaml}"
WRAPPER="${WRAPPER:-${SCRIPT_DIR}/run_gpt56_sol_new_harness_108.sh}"
OCR_ENDPOINT_FILE="${OCR_ENDPOINT_FILE:-${SCRIPT_DIR}/results/ocr_dsv4_nokill_20260827/vision_mcp_endpoint.env}"
POLL_SECONDS="${POLL_SECONDS:-60}"
TMUX_BIN="${TMUX_BIN:-/usr/bin/tmux}"

tmux_cmd() {
  env -u LD_LIBRARY_PATH TERMINFO=/lib/terminfo "$TMUX_BIN" "$@"
}

: "${SOL_API_KEY:?SOL_API_KEY must be provided through the tmux environment}"
: "${LUNA_API_KEY:?LUNA_API_KEY must be provided through the tmux environment}"

timestamp() {
  date -u '+%Y-%m-%dT%H:%M:%SZ'
}

echo "[$(timestamp)] Waiting for DeepSeek Harness session: ${WAIT_SESSION}"
while tmux_cmd has-session -t "$WAIT_SESSION" 2>/dev/null; do
  sleep "$POLL_SECONDS"
done

completed=0
dsv4_preds="${SCRIPT_DIR}/results/natural270_deepseek_v4_flash_vision_exp_agent_harness_ocr_quality_fixed_c5_20260827/preds.jsonl"
if [[ -f "$dsv4_preds" ]]; then
  completed="$(wc -l < "$dsv4_preds")"
fi
echo "[$(timestamp)] DeepSeek Harness session ended (pred rows=${completed}); launching GPT-5.6 Harness runs."

if [[ ! -f "$OCR_ENDPOINT_FILE" ]]; then
  echo "[$(timestamp)] Missing OCR endpoint file: $OCR_ENDPOINT_FILE" >&2
  exit 1
fi

# shellcheck disable=SC1090
source "$OCR_ENDPOINT_FILE"
if [[ -z "${MCP_URL:-}" ]]; then
  echo "[$(timestamp)] OCR endpoint file does not define MCP_URL." >&2
  exit 1
fi
VISION_MCP_URL="${MCP_URL%/}/sse"

launch_run() {
  local session="$1"
  local model="$2"
  local api_key="$3"
  local result_dir="$4"
  local artifact_root="$5"
  local run_name="$6"

  if tmux_cmd has-session -t "$session" 2>/dev/null; then
    echo "[$(timestamp)] Session already exists, skipping duplicate launch: $session"
    return 0
  fi

  mkdir -p "$result_dir" "$artifact_root"
  tmux_cmd new-session -d -s "$session" -n bootstrap
  tmux_cmd set-environment -t "$session" LLM_API_KEY "$api_key"
  tmux_cmd set-environment -t "$session" LLM_BASE_URL "https://northgate.xiaobei.top/v1"
  tmux_cmd set-environment -t "$session" LLM_MODEL "$model"
  tmux_cmd set-environment -t "$session" LLM_TEMPERATURE "0.1"
  tmux_cmd set-environment -t "$session" DATA "$DATA"
  tmux_cmd set-environment -t "$session" VIDEOS_ROOT "$VIDEOS_ROOT"
  tmux_cmd set-environment -t "$session" CONFIG "$CONFIG"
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
  tmux_cmd set-environment -t "$session" PREFLIGHT_TIMEOUT "600"
  tmux_cmd set-environment -t "$session" AGENT_ERROR_RETRIES "0"
  tmux_cmd set-environment -t "$session" HARNESS_NO_FORCED_TOOL_CHOICE "0"
  tmux_cmd new-window -t "$session" -n run -c "$SCRIPT_DIR" "bash '$WRAPPER'"
  tmux_cmd kill-window -t "${session}:bootstrap"
  echo "[$(timestamp)] Started $model in tmux session $session"
}

launch_run \
  "nva_nat270_gpt56sol_agent_harness_ocr_quality_c5_after_dsv4" \
  "gpt-5.6-sol" \
  "$SOL_API_KEY" \
  "${SCRIPT_DIR}/results/natural270_gpt56_sol_xhigh_agent_harness_ocr_quality_c5_20260827" \
  "/gpfs/shared_data/qiji/nex-vlm/xietianci/videounderstand/nexvideoagent_artifacts_gpt56_sol_nat270" \
  "natural270_gpt56_sol_xhigh_agent_harness_ocr_quality_c5"

launch_run \
  "nva_nat270_gpt56luna_agent_harness_ocr_quality_c5_after_dsv4" \
  "gpt-5.6-luna" \
  "$LUNA_API_KEY" \
  "${SCRIPT_DIR}/results/natural270_gpt56_luna_xhigh_agent_harness_ocr_quality_c5_20260827" \
  "/gpfs/shared_data/qiji/nex-vlm/xietianci/videounderstand/nexvideoagent_artifacts_gpt56_luna_nat270" \
  "natural270_gpt56_luna_xhigh_agent_harness_ocr_quality_c5"

echo "[$(timestamp)] Both GPT-5.6 Harness jobs have been submitted."
