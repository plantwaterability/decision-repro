#!/usr/bin/env bash
# Install the sleabhac unified Text + Vision engine environment with uv and verify it on the GPU.
#
#   1. uv sync --frozen                     installs Python 3.12 and the exact uv.lock environment
#   2. uv run --frozen python selfcheck.py  runs the GPU, FLA, ONNX-GPU PP-OCRv5, and file self-check
#                                           (`bash install.sh --no-check` skips step 2)
#
# Requires uv (https://docs.astral.sh/uv/) and system libraries libgl1 and libglib2.0-0 (for OpenCV).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
command -v uv > /dev/null || { echo "install.sh: uv is not installed (https://docs.astral.sh/uv/getting-started/installation/)" >&2; exit 1; }
uv sync --frozen
if [ "${1:-}" = "--no-check" ]; then
  echo "install.sh: installed (self-check skipped)"
  exit 0
fi
uv run --frozen python selfcheck.py
