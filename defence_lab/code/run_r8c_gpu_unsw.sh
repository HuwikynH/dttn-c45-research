#!/usr/bin/env bash
# R8c, UNSW part on GPU (moved from the CPU runner to finish sooner).
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
for s in 6 7 8 9 10; do
  "${PYTHON:-python3}" -W ignore defence_lab/code/certify.py --dataset unsw --seed $s --tau nz >> defence_lab/results/r8c_gpu_runner.log 2>&1
  echo "$(TZ=UTC-7 date '+%F %T') unsw seed $s done" >> defence_lab/results/r8c_gpu_runner.log
done
echo "ALL DONE" >> defence_lab/results/r8c_gpu_runner.log
