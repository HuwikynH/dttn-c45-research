#!/usr/bin/env bash
# R8c (descriptive check of Proposition 2): certificate vs measured JS, IA-DGSA-GAT with tau = non-zero median,
# seeds 6-10, both datasets. CPU only (GPU hidden) so it never competes with GPU jobs.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
for ds in ciciot unsw; do
  for s in 6 7 8 9 10; do
    "${PYTHON:-python3}" -W ignore defence_lab/code/certify.py --dataset $ds --seed $s --cpu --tau nz >> defence_lab/results/r8c_runner.log 2>&1
    echo "$(TZ=UTC-7 date '+%F %T') $ds seed $s done" >> defence_lab/results/r8c_runner.log
  done
done
echo "ALL DONE" >> defence_lab/results/r8c_runner.log
