#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# PaddleOCR 3.0 with CUDA 11.8 returns empty detections on the smoke image.
# Reserve the normal cluster pod, but run PaddleOCR inference on CPU.
export JOB_NAME="${JOB_NAME:-nex-video-agent-ocr-reliable}"
export GPU_NUMS="${GPU_NUMS:-1}"
export PADDLEOCR_DEVICE=cpu
export PADDLEOCR_TEXT_DETECTION_MODEL_NAME="${PADDLEOCR_TEXT_DETECTION_MODEL_NAME:-PP-OCRv5_mobile_det}"
export PADDLEOCR_ENABLE_NEW_IR="${PADDLEOCR_ENABLE_NEW_IR:-0}"
export VISION_MCP_OCR_DEBUG="${VISION_MCP_OCR_DEBUG:-0}"

exec "${SCRIPT_DIR}/run_mcp_server.sh"
