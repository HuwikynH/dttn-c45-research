#!/usr/bin/env bash
# Recompute edge-attack metrics (JS fix) for the paper runs; predictions are unchanged.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src CUDA_VISIBLE_DEVICES=0
P="${PYTHON:-python3}"
for root in artifacts/paper_ciciot_20261015_1050 artifacts/paper_unsw_20261015_1105 artifacts/confirm_ciciot_20261015_1132 artifacts/confirm_unsw_20261015_1153; do
  for dir in "$root"/*/; do
    dir=${dir%/}; [ -d "$dir/baseline" ] || continue
    [ -d "$dir/attacks_before_jsfix" ] || mv "$dir/attacks" "$dir/attacks_before_jsfix"
    echo "$(TZ=UTC-7 date '+%H:%M:%S') $dir" | tee -a "$root/progress.log"
    $P -W ignore -m xai_robustness.cli evaluate-attacks --config "$root/config.yaml" --run-dir "$dir/baseline" \
      --output-dir "$dir/attacks" > "$dir.attacks_jsfix.log" 2>&1
    $P -W ignore scripts/diagnose_runs.py --baseline-dir "$dir/baseline" --attack-dir "$dir/attacks" \
      --output-dir "$dir/diagnosis" > "$dir.diagnosis_jsfix.log" 2>&1
  done
  $P -W ignore scripts/paper_table.py --root "$root" > /dev/null
done
echo DONE
