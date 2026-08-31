#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 <out-dir> <limit> <threads>" >&2
  exit 2
fi

OUT_DIR=$1
LIMIT=$2
THREADS=$3

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DATA_PATH="${HARNESS_DATA_PATH:-${SCRIPT_DIR}/annotations/videomme_long_finegrained_v2_core270_naturalized_20260824/final_bundle_270/eval.jsonl}"
VIDEOS_ROOT="${HARNESS_VIDEOS_ROOT:-/gpfs/shared_data/chenli/bench_for_video_agent/videomme/data}"
CONFIG_PATH="${SCRIPT_DIR}/video_understanding_agent_gpt56_finegrained_alltools_ocr_noledger_xhigh.yaml"
CREDENTIAL_SESSION="${HARNESS_CREDENTIAL_TMUX_SESSION:-nva_gpt56_sol_newharness_overlap5_b14w20_20260821}"
TMUX_BIN="${HARNESS_TMUX_BIN:-/usr/bin/tmux}"

read_tmux_value() {
  local variable_name=$1
  local entry
  entry=$("${TMUX_BIN}" show-environment -t "${CREDENTIAL_SESSION}" "${variable_name}")
  if [[ "${entry}" != "${variable_name}="* ]]; then
    echo "${variable_name} is unavailable in tmux session ${CREDENTIAL_SESSION}" >&2
    exit 1
  fi
  printf '%s' "${entry#*=}"
}

export LLM_API_KEY="$(read_tmux_value LLM_API_KEY)"
export VISION_MCP_URL="$(read_tmux_value VISION_MCP_URL)"
export LLM_BASE_URL="${LLM_BASE_URL:-https://northgate.xiaobei.top/v1}"
export LLM_MODEL="${LLM_MODEL:-gpt-5.6-sol}"
export LLM_TEMPERATURE="${LLM_TEMPERATURE:-0.1}"

mkdir -p "${OUT_DIR}" "${OUT_DIR}/partial_traces" "${OUT_DIR}/artifacts"

exec python "${SCRIPT_DIR}/eval_traffic_open_qa.py" \
  --data "${DATA_PATH}" \
  --videos_root "${VIDEOS_ROOT}" \
  --config "${CONFIG_PATH}" \
  --limit "${LIMIT}" \
  --out "${OUT_DIR}/preds.jsonl" \
  --raw_out "${OUT_DIR}/raw.jsonl" \
  --trace_out "${OUT_DIR}/traces.jsonl" \
  --summary_out "${OUT_DIR}/summary.json" \
  --exp_log "${OUT_DIR}/experiment_log.jsonl" \
  --run_name natural270_gpt56_sol_harness_noforced_watch16 \
  --resume \
  --threads "${THREADS}" \
  --temperature 0.1 \
  --max_attempts_other 1 \
  --retry_on_agent_error 0 \
  --min_agent_error_retries 0 \
  --process_max_try 1 \
  --skip_agent_errors \
  --artifact_mode path \
  --artifact_root "${OUT_DIR}/artifacts" \
  --harness_control \
  --harness_tool_retries 2 \
  --harness_retry_backoff_sec 0.5 \
  --harness_budget_profile quality \
  --harness_max_model_calls 14 \
  --harness_max_tool_calls 36 \
  --harness_max_watch_clip_calls 16 \
  --harness_max_subagent_calls 1 \
  --harness_max_run_seconds 3600 \
  --harness_final_answer_reserve_sec 180 \
  --harness_default_tool_start_guard_sec 30 \
  --harness_evidence_saturation 4 \
  --harness_max_timeline_sample_frames 720 \
  --harness_max_scratch_read_lines 200 \
  --harness_event_order_glance_frames 32 \
  --partial_trace_dir "${OUT_DIR}/partial_traces" \
  --llm_retry_attempts 2 \
  --llm_client_max_retries 0 \
  --llm_timeout_sec 1800 \
  --harness_no_forced_tool_choice \
  --no_judge
