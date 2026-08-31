#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/gpfs/users/i-xietianci/workspace/miniconda3/bin/python}"
TMUX_BIN="${TMUX_BIN:-/usr/bin/tmux}"
BASE_URL="${LLM_BASE_URL:-https://northgate.xiaobei.top/v1}"
MODEL="${LLM_MODEL:-qwen3.5-397b-a17b}"
POLL_SECONDS="${POLL_SECONDS:-300}"
DATA="${SCRIPT_DIR}/annotations/videomme_long_finegrained_v2_core270_naturalized_20260824/final_bundle_270/eval.jsonl"
VIDEOS_ROOT="/gpfs/shared_data/chenli/bench_for_video_agent/videomme/data"
STATE_DIR="${SCRIPT_DIR}/results/qwen397_direct_resume_waiter_20260827"
mkdir -p "$STATE_DIR"
: "${LLM_API_KEY:?LLM_API_KEY must be provided through tmux environment}"

tmux_cmd() { env -u LD_LIBRARY_PATH TERMINFO=/lib/terminfo "$TMUX_BIN" "$@"; }
now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }

probe_payload='{"model":"qwen3.5-397b-a17b","messages":[{"role":"user","content":"Reply with OK only."}],"max_tokens":64,"temperature":0}'
echo "[$(now)] Waiting for $MODEL to recover; probe interval=${POLL_SECONDS}s"
while true; do
  code="$(curl -sS --max-time 120 -o "$STATE_DIR/probe.json" -w '%{http_code}' \
    "${BASE_URL%/}/chat/completions" \
    -H "Authorization: Bearer $LLM_API_KEY" \
    -H 'Content-Type: application/json' \
    -d "$probe_payload" || true)"
  if [[ "$code" == "200" ]] && "$PYTHON_BIN" -c 'import json,sys; d=json.load(open(sys.argv[1])); raise SystemExit(0 if d.get("choices") else 1)' "$STATE_DIR/probe.json"; then
    echo "[$(now)] Probe passed; launching 64f and 128f resume jobs."
    break
  fi
  echo "[$(now)] Probe unavailable (HTTP ${code:-curl_error}); retrying later."
  sleep "$POLL_SECONDS"
done

launch() {
  local session="$1" frames="$2" out="$3"
  if tmux_cmd has-session -t "$session" 2>/dev/null; then
    echo "[$(now)] Session already exists, skipping: $session"
    return 0
  fi
  tmux_cmd new-session -d -s "$session" -n bootstrap
  tmux_cmd set-environment -t "$session" LLM_API_KEY "$LLM_API_KEY"
  tmux_cmd new-window -t "$session" -n run -c "$SCRIPT_DIR" \
    "exec env PYTHONUNBUFFERED=1 '$PYTHON_BIN' '$SCRIPT_DIR/eval_direct_uniform_frames.py' --data '$DATA' --videos-root '$VIDEOS_ROOT' --out-dir '$out' --model '$MODEL' --base-url '$BASE_URL' --threads 20 --num-frames '$frames' --input-mode frames --frame-jpeg-quality 95 --image-detail high --reasoning-effort xhigh --max-completion-tokens 81920 --timeout 3600 --retries 2 --skip-probe --resume >> '$out/run.log' 2>&1"
  tmux_cmd kill-window -t "${session}:bootstrap"
  echo "[$(now)] Started $session"
}

launch nva_nat270_q397_direct64_c20_resume 64 \
  "$SCRIPT_DIR/results/natural270_qwen35_397b_a17b_direct_f64_xhigh_tok81920_c50_20260827"
launch nva_nat270_q397_direct128_c20_resume 128 \
  "$SCRIPT_DIR/results/natural270_qwen35_397b_a17b_direct_f128_xhigh_tok81920_c50_20260827"
echo "[$(now)] Both Qwen397 resume jobs submitted."
