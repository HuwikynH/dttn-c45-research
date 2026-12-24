#!/usr/bin/env bash
# Run one lab round over several seeds (parallel, 2 CPU threads each) and summarise it.
# Usage: CUDA_VISIBLE_DEVICES=0 SEEDS="1 2 3 4 5" [PAR=3] [CONFIG=...] [FEATURE_SET=unsw] [ATTACKS="..."] [FAITH=1] \
#        defence_lab/code/run_round.sh <round-name> <variant> [<variant> ...]
# [DROP="IAT"] removes columns after scaling (ablation).
# RESULTS_DIR selects an output root for new experiments.
# PAR caps how many seeds run at once (~1.3 GB VRAM each); default: all at once.
set -euo pipefail
cd "$(dirname "$0")/../.."
NAME="$1"; shift
OUT="${RESULTS_DIR:-defence_lab/results}/$NAME"
mkdir -p "$OUT"
printf '%s\n' "$@" > "$OUT/variants.txt"
git rev-parse --short HEAD > "$OUT/commit.txt"
export PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
P="${PYTHON:-python3}"
log() { echo "$(TZ=UTC-7 date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$OUT/progress.log"; }
log "start: seeds ${SEEDS:-1 2 3 4 5}; config ${CONFIG:-configs/thesis_t2.yaml}; feature set ${FEATURE_SET:-ciciot}; parallel ${PAR:-all}"
status=0
running=0
for s in ${SEEDS:-1 2 3 4 5}; do
  if [[ -n "${PAR:-}" && $running -ge $PAR ]]; then wait -n || status=1; running=$((running - 1)); fi
  $P -W ignore defence_lab/code/lab.py --config "${CONFIG:-configs/thesis_t2.yaml}" --feature-set "${FEATURE_SET:-ciciot}" \
    --seed "$s" --variants "$@" --out "$OUT" ${ATTACKS:+--attacks $ATTACKS} ${FAITH:+--faith} ${SET:+--set $SET} ${EDGE_BUDGETS:+--edge-budgets $EDGE_BUDGETS} ${FAITH_K:+--faith-k $FAITH_K} ${CURVES:+--save-curves} ${DROP:+--drop-after $DROP} > "$OUT/seed$s.log" 2>&1 &
  running=$((running + 1))
done
while [[ $running -gt 0 ]]; do wait -n || status=1; running=$((running - 1)); done
[[ $status == 0 ]] || { log "FAILED (see seed*.log)"; exit 1; }
$P defence_lab/code/summarize.py "$OUT" > "$OUT/summary.md"
log "done"
