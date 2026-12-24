#!/usr/bin/env bash
# Multi-seed pilot: baseline + random edge controls, both driven by one config.
# Usage: scripts/run_pilot.sh [config] [run-name] [extra CLI flags, e.g. --cpu]
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${1:-configs/pilot.yaml}"
NAME="${2:-pilot_$(TZ=UTC-7 date +%Y%m%d_%H%M)}"
shift $(( $# > 2 ? 2 : $# ))
# Shared server venv when present, otherwise the python3 on PATH; override with PYTHON=...
PYTHON="${PYTHON:-python3}"
export PYTHONPATH=src

mkdir -p "artifacts/$NAME"
nvidia-smi > "artifacts/$NAME/nvidia_smi.txt" 2>&1 || true
"$PYTHON" -m xai_robustness.cli baseline --config "$CONFIG" --output-dir "artifacts/$NAME/baseline" "$@" \
  2>&1 | tee "artifacts/$NAME/baseline.log"
"$PYTHON" -m xai_robustness.cli evaluate-attacks --config "$CONFIG" --run-dir "artifacts/$NAME/baseline" \
  --output-dir "artifacts/$NAME/attacks" "$@" 2>&1 | tee "artifacts/$NAME/attacks.log"
echo "Done: artifacts/$NAME"
