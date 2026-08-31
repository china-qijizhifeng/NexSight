#!/bin/bash
set -euo pipefail

export PATH=/gpfs/envs/miniconda3/bin:$PATH
export HOME=/gpfs/users/i-xietianci
NORTHJOB_PYTHON=/gpfs/envs/miniconda3/bin/python

# Submit one long-running GPU pod for the vision MCP service.
JOB_NAME="${JOB_NAME:-nex-video-agent-vision-mcp}"
GPU_NUMS="${GPU_NUMS:-1}"
NNODES=1
NPROC_PER_NODE=1
GPU_PER_NODE="$GPU_NUMS"
K8S_PRIORITY="${K8S_PRIORITY:-3}"
K8S_TTL="${K8S_TTL:-500}"
K8S_QUEUE="${K8S_QUEUE:-bg-agentic-coding}"
K8S_NAMESPACE="${K8S_NAMESPACE:-bg-agentic-coding}"
K8S_IMAGE="${K8S_IMAGE:-harbor.local.clusters/bp/nemo:26.02.nemotron_3_super.BPLM.post1}"

WORKSPACE="$(cd "$(dirname "$0")/../../.." && pwd)"
MCP_PORT="${MCP_PORT:-8000}"
PADDLEOCR_DEVICE="${PADDLEOCR_DEVICE:-gpu:0}"
PADDLEOCR_LANG="${PADDLEOCR_LANG:-en}"
PADDLEOCR_TEXT_DETECTION_MODEL_NAME="${PADDLEOCR_TEXT_DETECTION_MODEL_NAME:-PP-OCRv5_mobile_det}"
PADDLEOCR_ENABLE_NEW_IR="${PADDLEOCR_ENABLE_NEW_IR:-0}"
PADDLE_PDX_CACHE_HOME="${PADDLE_PDX_CACHE_HOME:-/gpfs/shared_data/chenli/models/paddleocr_mcp_cache}"
VIDEO_OCR_RESULTS_DIR="${VIDEO_OCR_RESULTS_DIR:-/gpfs/shared_data/chenli/mcp_outputs/video_ocr_frames}"
MCP_ENDPOINT_FILE="${MCP_ENDPOINT_FILE:-/gpfs/shared_data/chenli/mcp_outputs/vision_mcp_endpoint.env}"
PYTHON_BIN="${PYTHON_BIN:-${WORKSPACE}/.venv_ocr/bin/python}"

USER_ENV_VARS="WORKSPACE:${WORKSPACE},PYTHON_BIN:${PYTHON_BIN},MCP_PORT:${MCP_PORT},PADDLEOCR_DEVICE:${PADDLEOCR_DEVICE},PADDLEOCR_LANG:${PADDLEOCR_LANG},PADDLEOCR_TEXT_DETECTION_MODEL_NAME:${PADDLEOCR_TEXT_DETECTION_MODEL_NAME},PADDLEOCR_ENABLE_NEW_IR:${PADDLEOCR_ENABLE_NEW_IR},PADDLE_PDX_CACHE_HOME:${PADDLE_PDX_CACHE_HOME},PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK:True,VISION_MCP_ENABLE_TORCH_MODELS:0,VIDEO_OCR_RESULTS_DIR:${VIDEO_OCR_RESULTS_DIR},MCP_ENDPOINT_FILE:${MCP_ENDPOINT_FILE}"

if [ ! -x "$PYTHON_BIN" ]; then
    echo "ERROR: Python env not found or not executable: $PYTHON_BIN" >&2
    exit 1
fi

if [ ! -d "$PADDLE_PDX_CACHE_HOME/official_models/PP-OCRv5_server_det" ] || [ ! -d "$PADDLE_PDX_CACHE_HOME/official_models/PP-OCRv5_server_rec" ]; then
    echo "ERROR: PaddleOCR cache is incomplete: $PADDLE_PDX_CACHE_HOME" >&2
    exit 1
fi

if [[ "$PADDLEOCR_DEVICE" == gpu* ]]; then
    if ! "$PYTHON_BIN" - <<'PY'
import sys
from importlib import metadata

try:
    metadata.version("paddlepaddle-gpu")
except metadata.PackageNotFoundError:
    print("ERROR: PADDLEOCR_DEVICE is GPU, but paddlepaddle-gpu is not installed.", file=sys.stderr)
    print("Install paddlepaddle-gpu in .venv_ocr or set PADDLEOCR_DEVICE=cpu explicitly.", file=sys.stderr)
    sys.exit(1)
PY
    then
        exit 1
    fi
fi

echo "=========================================="
echo "Vision MCP Submit Configuration"
echo "=========================================="
echo "Job Name:           $JOB_NAME"
echo "GPU:                $GPU_NUMS"
echo "Workspace:          $WORKSPACE"
echo "Image:              $K8S_IMAGE"
echo "Queue/Namespace:    $K8S_QUEUE / $K8S_NAMESPACE"
echo "Port:               $MCP_PORT"
echo "Python:             $PYTHON_BIN"
echo "PaddleOCR device:   $PADDLEOCR_DEVICE"
echo "PaddleOCR lang:     $PADDLEOCR_LANG"
echo "PaddleX cache:      $PADDLE_PDX_CACHE_HOME"
echo "Endpoint file:      $MCP_ENDPOINT_FILE"
echo "Ingress:            Volcano svc, network policy disabled"
echo "=========================================="

"$NORTHJOB_PYTHON" \
    "$WORKSPACE/examples/video_understanding_agent/vision_expert_models_mcp/submit_mcp_server_job.py" \
    --job-name "$JOB_NAME" \
    --workspace "$WORKSPACE" \
    --command "$WORKSPACE/examples/video_understanding_agent/vision_expert_models_mcp/serve_mcp_server.sh" \
    --mcp-port "$MCP_PORT" \
    --nproc-per-node "$NPROC_PER_NODE" \
    --gpu-per-node "$GPU_PER_NODE" \
    --nnodes "$NNODES" \
    --k8s-priority "$K8S_PRIORITY" \
    --k8s-ttl "$K8S_TTL" \
    --k8s-queue "$K8S_QUEUE" \
    --k8s-namespace "$K8S_NAMESPACE" \
    --k8s-images "$K8S_IMAGE" \
    --user-env-var "$USER_ENV_VARS" \
    ${DRY_RUN:+--dry-run}

echo ""
echo "=========================================="
if [ -n "${DRY_RUN:-}" ]; then
    echo "MCP job dry-run completed"
else
    echo "MCP job submitted"
fi
echo "Job Name: $JOB_NAME"
echo "After the pod is ready, use the pod DNS/IP on port $MCP_PORT, e.g. /health or /sse."
echo "=========================================="
