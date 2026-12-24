#!/usr/bin/env bash
# Paper experiments: every model on one dataset config -> baseline, edge attacks, faithfulness, diagnosis.
# Usage: scripts/run_paper.sh <config> <run-name> [extra baseline flags]
# GPU: set CUDA_VISIBLE_DEVICES (e.g. 0); add --cpu as an extra flag to force CPU.
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="$1"
NAME="$2"
shift 2
PYTHON="${PYTHON:-python3}"
export PYTHONPATH=src
ROOT="artifacts/$NAME"
mkdir -p "$ROOT"
nvidia-smi > "$ROOT/nvidia_smi.txt" 2>&1 || true
cp "$CONFIG" "$ROOT/config.yaml"
# Progress with timestamps (Vietnam time); follow it with: tail -f $ROOT/progress.log
log() { echo "$(TZ=UTC-7 date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$ROOT/progress.log"; }

# tag:kind:anchor_min[:gate_gamma]; override with MODELS="..." scripts/run_paper.sh ...
# Default = first (exploratory) paper run; the confirmatory run passes its own list.
MODELS="${MODELS:-mlp:mlp:0 sage:sage:0 gat:gat:0 sa-gat-0.25:sa-gat:0.25 sa-gat-0.5:sa-gat:0.5 sa-gat-0.75:sa-gat:0.75}"
for spec in $MODELS; do
  IFS=: read -r tag kind anchor gamma <<< "$spec"
  gamma="${gamma:-1.0}"
  out="$ROOT/$tag"
  log "=== $tag: baseline"
  "$PYTHON" -W ignore -m xai_robustness.cli baseline --config "$CONFIG" --model "$kind" --anchor-min "$anchor" --gate-gamma "$gamma" \
    --output-dir "$out/baseline" "$@" > "$out.baseline.log" 2>&1
  log "$tag: attacks"
  "$PYTHON" -W ignore -m xai_robustness.cli evaluate-attacks --config "$CONFIG" --run-dir "$out/baseline" \
    --output-dir "$out/attacks" > "$out.attacks.log" 2>&1
  if [[ "$kind" == *gat ]]; then
    log "$tag: faithfulness"
    "$PYTHON" -W ignore -m xai_robustness.cli evaluate-faithfulness --config "$CONFIG" --run-dir "$out/baseline" \
      --output-dir "$out/faithfulness" > "$out.faithfulness.log" 2>&1
  fi
  log "$tag: diagnosis"
  "$PYTHON" -W ignore scripts/diagnose_runs.py --baseline-dir "$out/baseline" --attack-dir "$out/attacks" \
    --output-dir "$out/diagnosis" > "$out.diagnosis.log" 2>&1
done
log "Done: $ROOT"
