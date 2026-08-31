#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/gpfs/users/i-xietianci/workspace/miniconda3/bin/python}"
DATA="${DATA:-${SCRIPT_DIR}/annotations/videomme_long_finegrained_v1/dataset_bundle/eval.jsonl}"
VIDEOS_ROOT="${VIDEOS_ROOT:-/gpfs/shared_data/chenli/bench_for_video_agent/videomme/data}"
CONFIG="${SCRIPT_DIR}/video_understanding_agent_qwen35b_a3b_finegrained_alltools.yaml"
RESULTS_DIR="${RESULTS_DIR:-${SCRIPT_DIR}/results/qwen35b_a3b_finegrained_alltools_20260804}"
OUT="${RESULTS_DIR}/preds.jsonl"
RAW_OUT="${RESULTS_DIR}/raw.jsonl"
TRACE_OUT="${RESULTS_DIR}/traces.jsonl"
SUMMARY_OUT="${RESULTS_DIR}/summary.json"
EXP_LOG="${RESULTS_DIR}/experiment_log.jsonl"
HEALTH_BODY="/tmp/qwen35b_finegrained_alltools_health.json"

: "${LLM_API_KEY:?LLM_API_KEY must be set in the environment}"
: "${LLM_BASE_URL:?LLM_BASE_URL must be set in the environment}"
: "${VISION_MCP_URL:?VISION_MCP_URL must be set and include /sse}"
: "${LLM_MODEL:=qwen3.5-35b-a3b}"
: "${LLM_TEMPERATURE:=0.1}"
export LLM_MODEL LLM_TEMPERATURE

mkdir -p "${RESULTS_DIR}"

"${PYTHON_BIN}" "${SCRIPT_DIR}/validate_alltools_agent.py" \
  --config "${CONFIG}" \
  --mcp-url "${VISION_MCP_URL}" \
  --timeout 60 \
  --smoke-ocr "${SCRIPT_DIR}/vision_expert_models_mcp/ocr_smoke_known.png"

health_payload="$(
  jq -cn --arg model "${LLM_MODEL}" '{
    model: $model,
    messages: [{role: "user", content: "Reply with OK only."}],
    max_tokens: 64,
    temperature: 0
  }'
)"
health_status="$(
  curl -sS \
    --output "${HEALTH_BODY}" \
    --write-out '%{http_code}' \
    --header "Authorization: Bearer ${LLM_API_KEY}" \
    --header 'Content-Type: application/json' \
    --data "${health_payload}" \
    "${LLM_BASE_URL%/}/chat/completions"
)"
if [[ "${health_status}" != "200" ]]; then
  printf 'ERROR: model health probe failed with HTTP %s\n' "${health_status:-network_error}" >&2
  exit 1
fi

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/run_eval_until_complete.py" \
  --data "${DATA}" \
  --out "${OUT}" \
  --summary_out "${SUMMARY_OUT}" \
  --max_rounds 6 \
  --sleep_seconds 60 \
  --eval_script "${SCRIPT_DIR}/eval_traffic_open_qa.py" \
  -- \
  --data "${DATA}" \
  --videos_root "${VIDEOS_ROOT}" \
  --config "${CONFIG}" \
  --out "${OUT}" \
  --raw_out "${RAW_OUT}" \
  --trace_out "${TRACE_OUT}" \
  --summary_out "${SUMMARY_OUT}" \
  --exp_log "${EXP_LOG}" \
  --run_name qwen35b_a3b_finegrained_v1_alltools_t4_resume \
  --resume \
  --threads 4 \
  --no_judge \
  --temperature 0.1 \
  --max_attempts_other 1 \
  --retry_on_agent_error 0 \
  --min_agent_error_retries 0 \
  --skip_agent_errors
