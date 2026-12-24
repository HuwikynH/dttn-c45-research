#!/usr/bin/env bash
# Thesis T3 (scale-up): 500k flows per seed, full-batch training, GPU kNN; edge-injection evaluation.
# Usage: CUDA_VISIBLE_DEVICES=0 scripts/run_thesis_t3.sh configs/thesis_t3_scale.yaml <run-name>
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="$1"; NAME="$2"; shift 2
P="${PYTHON:-python3}"
export PYTHONPATH=src
ROOT="artifacts/$NAME"
mkdir -p "$ROOT"
cp "$CONFIG" "$ROOT/config.yaml"
log() { echo "$(TZ=UTC-7 date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$ROOT/progress.log"; }
# Most memory-hungry first, so it starts while the GPU is free; override order with ORDER="gat sage ...".
declare -A FLAGS=(
  [mlp]="--model mlp"
  [sage]="--model sage"
  [gat]="--model gat"
  [dgsa-gat-0.5]="--model dgsa-gat --anchor-min 0.5 --gate-gamma 1.0"
)
SPECS=()
for tag in ${ORDER:-mlp sage gat dgsa-gat-0.5}; do SPECS+=("$tag|${FLAGS[$tag]}"); done
for spec in "${SPECS[@]}"; do
  tag="${spec%%|*}"; flags="${spec#*|}"; out="$ROOT/$tag"
  log "=== $tag: baseline ($flags)"
  # shellcheck disable=SC2086
  /usr/bin/time -f "$tag baseline wall=%es maxrss=%MKB" $P -W ignore -m xai_robustness.cli baseline --config "$CONFIG" \
    $flags --output-dir "$out/baseline" "$@" > "$out.baseline.log" 2>&1 || { log "$tag: baseline FAILED"; continue; }
  log "$tag: edge attacks"
  /usr/bin/time -f "$tag attacks wall=%es maxrss=%MKB" $P -W ignore -m xai_robustness.cli evaluate-attacks --config "$CONFIG" \
    --run-dir "$out/baseline" --output-dir "$out/attacks" > "$out.attacks.log" 2>&1 || log "$tag: attacks FAILED"
done
log "Done: $ROOT"
