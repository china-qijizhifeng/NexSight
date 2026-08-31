#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/gpfs/users/i-xietianci/workspace/miniconda3/bin/python}"
DATA="${DATA:-${SCRIPT_DIR}/annotations/videomme_long_finegrained_v1/dataset_bundle/eval.jsonl}"
VIDEOS_ROOT="${VIDEOS_ROOT:-/gpfs/shared_data/chenli/bench_for_video_agent/videomme/data}"
: "${NUM_FRAMES:=32}"
: "${INPUT_MODE:=frames}"
: "${FRAME_JPEG_QUALITY:=95}"
: "${SKIP_PROBE:=0}"
RESULTS_DIR="${RESULTS_DIR:-${SCRIPT_DIR}/results/gpt56_luna_direct_frames${NUM_FRAMES}_20260805}"

: "${LLM_API_KEY:?LLM_API_KEY must be set in the environment}"
: "${LLM_BASE_URL:?LLM_BASE_URL must be set in the environment}"
: "${LLM_MODEL:=gpt-5.6-luna}"
: "${REASONING_EFFORT:=xhigh}"
: "${THREADS:=10}"

export LLM_MODEL

extra_args=()
if [[ "${SKIP_PROBE}" == "1" ]]; then
  extra_args+=(--skip-probe)
fi

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/eval_direct_uniform_frames.py" \
  --data "${DATA}" \
  --videos-root "${VIDEOS_ROOT}" \
  --out-dir "${RESULTS_DIR}" \
  --model "${LLM_MODEL}" \
  --base-url "${LLM_BASE_URL}" \
  --threads "${THREADS}" \
  --num-frames "${NUM_FRAMES}" \
  --input-mode "${INPUT_MODE}" \
  --frame-jpeg-quality "${FRAME_JPEG_QUALITY}" \
  --frames-per-sheet 8 \
  --tile-width 384 \
  --tile-height 216 \
  --reasoning-effort "${REASONING_EFFORT}" \
  --max-completion-tokens 8192 \
  --timeout 600 \
  --retries 2 \
  "${extra_args[@]}" \
  --resume
