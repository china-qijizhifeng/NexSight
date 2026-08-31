#!/bin/bash
set -euo pipefail

WORKSPACE="${WORKSPACE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
MCP_DIR="${MCP_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-${WORKSPACE}/.venv/bin/python}"
HOST="${MCP_HOST:-0.0.0.0}"
PORT="${MCP_PORT:-8000}"

cd "$MCP_DIR"

# PaddleOCR defaults and model cache.
export LD_LIBRARY_PATH=/opt/conda/lib:${LD_LIBRARY_PATH:-}
export PADDLE_PDX_CACHE_HOME="${PADDLE_PDX_CACHE_HOME:-${WORKSPACE}/.cache/paddleocr}"
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="${PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK:-True}"
export PADDLEOCR_DEVICE="${PADDLEOCR_DEVICE:-gpu:0}"
export PADDLEOCR_LANG="${PADDLEOCR_LANG:-en}"
export PADDLEOCR_TEXT_DETECTION_MODEL_NAME="${PADDLEOCR_TEXT_DETECTION_MODEL_NAME:-PP-OCRv5_mobile_det}"
export PADDLEOCR_ENABLE_NEW_IR="${PADDLEOCR_ENABLE_NEW_IR:-0}"
export VISION_MCP_ENABLE_TORCH_MODELS="${VISION_MCP_ENABLE_TORCH_MODELS:-0}"

# Video OCR outputs.
export VIDEO_OCR_RESULTS_DIR="${VIDEO_OCR_RESULTS_DIR:-${WORKSPACE}/artifacts/vision_mcp/frames}"
export MCP_ENDPOINT_FILE="${MCP_ENDPOINT_FILE:-${WORKSPACE}/artifacts/vision_mcp/endpoint.env}"

# ReID is optional. These paths are placeholders until the repo/checkpoint are available.
export CLIPREID_REPO_DIR="${CLIPREID_REPO_DIR:-}"
export CLIPREID_CONFIG_PATH="${CLIPREID_CONFIG_PATH:-}"
export CLIPREID_WEIGHT_PATH="${CLIPREID_WEIGHT_PATH:-}"
export CLIPREID_DATASET_NAME="${CLIPREID_DATASET_NAME:-VehicleID}"
export CLIPREID_DEVICE_ID="${CLIPREID_DEVICE_ID:-0}"

mkdir -p "$VIDEO_OCR_RESULTS_DIR"
mkdir -p "$(dirname "$MCP_ENDPOINT_FILE")"

echo "Starting Vision MCP server"
echo "Workspace: $WORKSPACE"
echo "Python: $PYTHON_BIN"
echo "Address: ${HOST}:${PORT}"
echo "PaddleX cache: $PADDLE_PDX_CACHE_HOME"
echo "PaddleOCR device: $PADDLEOCR_DEVICE"
echo "PaddleOCR lang: $PADDLEOCR_LANG"

if [[ "$PADDLEOCR_DEVICE" == gpu* ]]; then
    "$PYTHON_BIN" - <<'PY'
import sys

try:
    import paddle
except Exception as exc:
    print(f"ERROR: failed to import Paddle before starting GPU OCR: {exc}", file=sys.stderr)
    sys.exit(1)

if not paddle.is_compiled_with_cuda():
    print("ERROR: PADDLEOCR_DEVICE is GPU, but the current Paddle install is CPU-only.", file=sys.stderr)
    sys.exit(1)
PY
fi

POD_NAME="${HOSTNAME:-$(hostname)}"
POD_IP="$(hostname -I | awk '{print $1}')"
POD_FQDN="$(hostname -f 2>/dev/null || true)"
{
    echo "MCP_HOST=$HOST"
    echo "MCP_PORT=$PORT"
    echo "MCP_POD_NAME=$POD_NAME"
    echo "MCP_POD_IP=$POD_IP"
    echo "MCP_POD_FQDN=$POD_FQDN"
    echo "MCP_URL=http://${POD_IP}:${PORT}"
    if [ -n "$POD_FQDN" ]; then
        echo "MCP_FQDN_URL=http://${POD_FQDN}:${PORT}"
    fi
    echo "MCP_HEALTH_URL=http://${POD_IP}:${PORT}/health"
    echo "UPDATED_AT=$(date -Iseconds)"
} > "$MCP_ENDPOINT_FILE"
echo "Endpoint file: $MCP_ENDPOINT_FILE"
echo "Health URL: http://${POD_IP}:${PORT}/health"

exec "$PYTHON_BIN" vision_mcp_server.py --port "$PORT" --host "$HOST"
