#!/bin/bash
set -euo pipefail

if [ "$#" -ne 5 ]; then
    echo "Usage: $0 {gpt|deepseek} {on|off} {smoke|full} SOURCE_TMUX OUTPUT_DIR" >&2
    exit 2
fi

MODEL_FAMILY="$1"
LEDGER_MODE="$2"
RUN_STAGE="$3"
SOURCE_TMUX="$4"
OUTPUT_DIR="$5"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKSPACE_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
DATA_FILE="$SCRIPT_DIR/annotations/videomme_long_finegrained_v2_core270_naturalized_20260824/final_bundle_270/eval.jsonl"
VIDEOS_ROOT="/gpfs/shared_data/chenli/bench_for_video_agent/videomme/data"
ENDPOINT_FILE="/gpfs/shared_data/chenli/mcp_outputs/vision_mcp_endpoint_matched_ablation_v2_20260831.env"

if [ ! -s "$ENDPOINT_FILE" ]; then
    echo "OCR endpoint file is missing: $ENDPOINT_FILE" >&2
    exit 1
fi
. "$ENDPOINT_FILE"
if [ -z "${MCP_URL:-}" ]; then
    echo "MCP_URL is absent from the endpoint file" >&2
    exit 1
fi

case "$MODEL_FAMILY" in
    gpt)
        export LLM_MODEL="gpt-5.6-sol"
        CONFIG_STEM="video_understanding_agent_gpt56_finegrained_alltools_ocr"
        MAX_MODEL_CALLS=24
        MAX_TOOL_CALLS=60
        MAX_WATCH_CALLS=32
        MAX_RUN_SECONDS=7200
        FINAL_RESERVE_SECONDS=300
        ;;
    deepseek)
        export LLM_MODEL="deepseek-v4-flash-vision-exp"
        CONFIG_STEM="video_understanding_agent_deepseek_v4_finegrained_alltools_ocr"
        MAX_MODEL_CALLS=14
        MAX_TOOL_CALLS=36
        MAX_WATCH_CALLS=24
        MAX_RUN_SECONDS=3600
        FINAL_RESERVE_SECONDS=180
        ;;
    *)
        echo "Unknown model family: $MODEL_FAMILY" >&2
        exit 2
        ;;
esac

case "$LEDGER_MODE" in
    on) CONFIG_FILE="$SCRIPT_DIR/${CONFIG_STEM}_ledger_ablation_v2_xhigh.yaml" ;;
    off) CONFIG_FILE="$SCRIPT_DIR/${CONFIG_STEM}_noledger_ablation_v2_xhigh.yaml" ;;
    *)
        echo "Unknown ledger mode: $LEDGER_MODE" >&2
        exit 2
        ;;
esac

case "$RUN_STAGE" in
    smoke)
        THREADS=1
        EVAL_DATA=<(sed -n '134p' "$DATA_FILE")
        ;;
    full)
        THREADS=20
        EVAL_DATA="$DATA_FILE"
        ;;
    *)
        echo "Unknown run stage: $RUN_STAGE" >&2
        exit 2
        ;;
esac

export LLM_BASE_URL="https://northgate.xiaobei.top/v1"
export LLM_TEMPERATURE="0.1"
export VISION_MCP_URL="${MCP_URL%/}/sse"
export NO_PROXY="${NO_PROXY:-},${MCP_POD_IP:-}"
export no_proxy="$NO_PROXY"

mkdir -p "$OUTPUT_DIR/artifacts" "$OUTPUT_DIR/partial_traces"

exec python "$SCRIPT_DIR/exec_with_tmux_secret.py" \
    --source-session "$SOURCE_TMUX" \
    --source-var LLM_API_KEY \
    --target-var LLM_API_KEY \
    -- \
    python "$SCRIPT_DIR/eval_traffic_open_qa.py" \
        --data "$EVAL_DATA" \
        --videos_root "$VIDEOS_ROOT" \
        --config "$CONFIG_FILE" \
        --limit 0 \
        --out "$OUTPUT_DIR/preds.jsonl" \
        --raw_out "$OUTPUT_DIR/raw.jsonl" \
        --trace_out "$OUTPUT_DIR/traces.jsonl" \
        --summary_out "$OUTPUT_DIR/summary.json" \
        --exp_log "$OUTPUT_DIR/experiment_log.jsonl" \
        --run_name "matched_v2_${MODEL_FAMILY}_ledger_${LEDGER_MODE}_${RUN_STAGE}" \
        --resume \
        --threads "$THREADS" \
        --artifact_mode path \
        --artifact_root "$OUTPUT_DIR/artifacts" \
        --harness_control \
        --harness_tool_retries 2 \
        --harness_retry_backoff_sec 0.5 \
        --harness_max_model_calls "$MAX_MODEL_CALLS" \
        --harness_max_tool_calls "$MAX_TOOL_CALLS" \
        --harness_max_watch_clip_calls "$MAX_WATCH_CALLS" \
        --harness_max_subagent_calls 1 \
        --harness_max_run_seconds "$MAX_RUN_SECONDS" \
        --harness_budget_profile quality \
        --harness_final_answer_reserve_sec "$FINAL_RESERVE_SECONDS" \
        --harness_default_tool_start_guard_sec 30 \
        --harness_evidence_saturation 4 \
        --harness_max_timeline_sample_frames 720 \
        --harness_max_scratch_read_lines 200 \
        --harness_global_glance_frames 0 \
        --harness_event_order_glance_frames 32 \
        --partial_trace_dir "$OUTPUT_DIR/partial_traces" \
        --harness_no_forced_tool_choice \
        --llm_retry_attempts 6 \
        --llm_client_max_retries 0 \
        --llm_timeout_sec 1800 \
        --no_judge \
        --temperature 0.1 \
        --max_attempts_other 1 \
        --max_attempts_traffic 2 \
        --retry_on_agent_error 0 \
        --skip_agent_errors \
        --min_agent_error_retries 0 \
        --process_max_try 1 \
        --post_time_tolerance_sec 2
