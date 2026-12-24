#!/usr/bin/env bash
# R8 (continued, development seeds 1-5): UNSW tuning/conservative rounds (re-run after an OOM), and R8d:
# tau = median of all training-edge lengths (old IA) vs median of the non-zero ones, both datasets.
set -euo pipefail
cd "$(dirname "$0")/../.."
TUNE="gnnguard01=model:gnnguard,thr:0.1 gnnguard03=model:gnnguard,thr:0.3 gnnguard05=model:gnnguard,thr:0.5 gat-jac01=model:gat,purify:0.01 gat-jac05=model:gat,purify:0.05 gat-jac10=model:gat,purify:0.1"
IA="ia-dgsa=model:dgsa-gat,graph:inv,att:inv"
IANZ="ia-dgsa-nz=model:dgsa-gat,graph:inv,att:inv,tau:nz"
U="CONFIG=configs/paper_unsw_v2.yaml"
rm -rf defence_lab/results/R8_tune_unsw
env SEEDS="1 2 3 4 5" PAR=3 $U FEATURE_SET=unsw SET="epochs=1000 patience=50" ATTACKS="linfM:0.25 explM:0.25 explX:0.25" \
  defence_lab/code/run_round.sh R8_tune_unsw $TUNE $IA \
  gat-at-expl1=model:gat,at:0.1,expl:1 gat-at-expl10=model:gat,at:0.1,expl:10 gat-at-expl100=model:gat,at:0.1,expl:100
env SEEDS="1 2 3 4 5" PAR=3 $U FEATURE_SET=unsw_cons SET="epochs=1000 patience=50" ATTACKS="linfM:0.25 explM:0.25" \
  defence_lab/code/run_round.sh R8_cons_unsw dgsa=model:dgsa-gat $IA $IANZ
env SEEDS="1 2 3 4 5" PAR=3 FEATURE_SET=ciciot_cons ATTACKS="valid:1.0 linfM:0.25 explM:0.25" \
  defence_lab/code/run_round.sh R8_cons_ciciot_nz $IANZ
env SEEDS="1 2 3 4 5" PAR=3 FAITH=1 ATTACKS="valid:1.0 linfM:0.25 explM:0.25 explX:0.25" \
  defence_lab/code/run_round.sh R8d_tau_ciciot dgsa=model:dgsa-gat $IA $IANZ
env SEEDS="1 2 3 4 5" PAR=3 FAITH=1 $U FEATURE_SET=unsw SET="epochs=1000 patience=50" ATTACKS="linfM:0.25 explM:0.25 explX:0.25" \
  defence_lab/code/run_round.sh R8d_tau_unsw dgsa=model:dgsa-gat $IA $IANZ
