#!/usr/bin/env bash
# R8e (descriptive): feature-attribution (XG-RAID-style) stability, seeds 6-10, both datasets, GPU 0.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
for ds in ciciot unsw; do
  for s in 6 7 8 9 10; do
    "${PYTHON:-python3}" -W ignore defence_lab/code/attrib.py --dataset $ds --seed $s >> defence_lab/results/r8e_runner.log 2>&1
    echo "$(TZ=UTC-7 date '+%F %T') $ds seed $s done" >> defence_lab/results/r8e_runner.log
  done
done
echo "ALL DONE" >> defence_lab/results/r8e_runner.log
