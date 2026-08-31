#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 <oracle|random> <images|tool> <out-dir>" >&2
  exit 2
fi

EVIDENCE_MODE=$1
DELIVERY_MODE=$2
OUT_DIR=$3

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DATA_PATH="${ORACLE_DATA_PATH:-${SCRIPT_DIR}/annotations/videomme_long_finegrained_v2_core270_naturalized_20260824/final_bundle_270/eval.jsonl}"
VIDEOS_ROOT="${ORACLE_VIDEOS_ROOT:-/gpfs/shared_data/chenli/bench_for_video_agent/videomme/data}"
CREDENTIAL_SESSION="${ORACLE_CREDENTIAL_TMUX_SESSION:-nva_gpt56_sol_newharness_overlap5_b14w20_20260821}"

secret_entry=$(tmux show-environment -t "${CREDENTIAL_SESSION}" LLM_API_KEY)
if [[ "${secret_entry}" != LLM_API_KEY=* ]]; then
  echo "LLM_API_KEY is unavailable in tmux session ${CREDENTIAL_SESSION}" >&2
  exit 1
fi
export LLM_API_KEY="${secret_entry#LLM_API_KEY=}"
unset secret_entry

export LLM_BASE_URL="${LLM_BASE_URL:-https://northgate.xiaobei.top/v1}"
export LLM_MODEL="${LLM_MODEL:-gpt-5.6-sol}"

exec python "${SCRIPT_DIR}/eval_oracle_evidence.py" \
  --data "${DATA_PATH}" \
  --videos-root "${VIDEOS_ROOT}" \
  --out-dir "${OUT_DIR}" \
  --evidence-mode "${EVIDENCE_MODE}" \
  --delivery "${DELIVERY_MODE}" \
  --global-frames 64 \
  --evidence-frames 32 \
  --sample-size 50 \
  --sample-seed oracle-diagnostic-v1 \
  --exclude-ocr \
  --threads "${ORACLE_THREADS:-50}" \
  --reasoning-effort xhigh \
  --max-completion-tokens 81920 \
  --timeout 1200 \
  --retries 2 \
  --frame-jpeg-quality 95 \
  --image-detail high \
  --resume
