#!/usr/bin/env bash
# R13: rerun the side experiments with the final configuration (three GPU jobs in parallel).
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P="${PYTHON:-python3}"
R=defence_lab/results
(
  SEEDS="6 7 8" PAR=1 CONFIG=configs/thesis_t3_scale_100k.yaml FEATURE_SET=ciciot_cons SET="epochs=1000 patience=50" \
    ATTACKS="valid:1.0 linfM:0.25 explM:0.25" defence_lab/code/run_round.sh R13a_scale200k_final \
    dgsa=model:dgsa-gat ia-nz-skip=model:dgsa-gat,graph:inv,att:inv,tau:nz,skip:1 > $R/r13a_runner.log 2>&1
) &
(
  for pair in ciciot:ciciot_cons unsw:unsw_cons; do
    for s in 6 7 8 9 10; do
      $P -W ignore defence_lab/code/attrib.py --dataset ${pair%%:*} --feature-set ${pair##*:} --seed $s \
        --models "sage (XG-RAID backbone)" mlp gat dgsa "ia-nz-skip (final)" --out $R/R13b_attrib_final >> $R/r13b_runner.log 2>&1
      echo "$(TZ=UTC-7 date '+%F %T') ${pair%%:*} seed $s done" >> $R/r13b_runner.log
    done
  done
  echo "ALL DONE" >> $R/r13b_runner.log
) &
(
  for pair in ciciot:ciciot_cons unsw:unsw_cons; do
    for s in 6 7 8 9 10; do
      $P -W ignore defence_lab/code/certify.py --dataset ${pair%%:*} --feature-set ${pair##*:} --seed $s --tau nz --skip \
        --out $R/R13c_certify_final >> $R/r13c_runner.log 2>&1
      echo "$(TZ=UTC-7 date '+%F %T') ${pair%%:*} seed $s done" >> $R/r13c_runner.log
    done
  done
  echo "ALL DONE" >> $R/r13c_runner.log
) &
wait
echo "R13 ALL DONE $(TZ=UTC-7 date '+%F %T')" >> $R/r13_all.log
