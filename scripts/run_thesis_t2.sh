#!/usr/bin/env bash
# Thesis T2 (defences): train defended and reference models, then evaluate edge injection (with and
# without graph purification) and relaxed L-inf feature PGD (fixed and rebuilt kNN graph).
# Usage: CUDA_VISIBLE_DEVICES=0 [PARALLEL=1] scripts/run_thesis_t2.sh configs/thesis_t2.yaml <run-name>
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="$1"; NAME="$2"; shift 2
P="${PYTHON:-python3}"
export PYTHONPATH=src
ROOT="artifacts/$NAME"
mkdir -p "$ROOT"
cp "$CONFIG" "$ROOT/config.yaml"
log() { echo "$(TZ=UTC-7 date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$ROOT/progress.log"; }
# tag | baseline flags
SPECS=(
  "gat|--model gat"
  "sage|--model sage"
  "dgsa-gat-0.5|--model dgsa-gat --anchor-min 0.5 --gate-gamma 1.0"
  "gat-at-edge|--model gat --adv-edge-budget 0.05"
  "gat-at-feat|--model gat --adv-feature-eps 0.25 --adv-feature-steps 10"
  "dgsa-at-feat|--model dgsa-gat --anchor-min 0.5 --gate-gamma 1.0 --adv-feature-eps 0.25 --adv-feature-steps 10"
)
run_spec() {
  local spec="$1"; shift
  local tag="${spec%%|*}" flags="${spec#*|}" out="$ROOT/${spec%%|*}"
  log "=== $tag: baseline ($flags)"
  # shellcheck disable=SC2086
  $P -W ignore -m xai_robustness.cli baseline --config "$CONFIG" $flags --output-dir "$out/baseline" "$@" > "$out.baseline.log" 2>&1
  log "$tag: edge attacks"
  $P -W ignore -m xai_robustness.cli evaluate-attacks --config "$CONFIG" --run-dir "$out/baseline" \
    --output-dir "$out/attacks" > "$out.attacks.log" 2>&1
  log "$tag: edge attacks + purification q99"
  $P -W ignore -m xai_robustness.cli evaluate-attacks --config "$CONFIG" --run-dir "$out/baseline" \
    --purify-quantile 0.99 --output-dir "$out/attacks_purify" > "$out.attacks_purify.log" 2>&1
  log "$tag: relaxed L-inf feature PGD"
  $P -W ignore -m xai_robustness.cli evaluate-feature-pgd --config "$CONFIG" --run-dir "$out/baseline" \
    --attack-space linf --graph-modes fixed rebuild --output-dir "$out/linf" > "$out.linf.log" 2>&1
  log "$tag: done"
}

# PARALLEL=1 runs every model configuration at the same time (each process needs ~1-1.5 GB VRAM);
# threads per process are capped so the CPU is not oversubscribed.
if [[ "${PARALLEL:-0}" == 1 ]]; then
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
  pids=()
  for spec in "${SPECS[@]}"; do
    run_spec "$spec" "$@" &
    pids+=($!)
  done
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  [[ $status == 0 ]] || { log "FAILED: at least one configuration failed (see *.log)"; exit 1; }
else
  for spec in "${SPECS[@]}"; do run_spec "$spec" "$@"; done
fi
log "Done: $ROOT"
