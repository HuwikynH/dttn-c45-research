#!/usr/bin/env bash
# R8 (development seeds 1-5): conservative invariant sets and published-baseline tuning, both datasets.
set -euo pipefail
cd "$(dirname "$0")/../.."
TUNE_C="gnnguard01=model:gnnguard,thr:0.1 gnnguard03=model:gnnguard,thr:0.3 gnnguard05=model:gnnguard,thr:0.5 gat-jac01=model:gat,purify:0.01 gat-jac05=model:gat,purify:0.05 gat-jac10=model:gat,purify:0.1"
IA="ia-dgsa=model:dgsa-gat,graph:inv,att:inv"
SEEDS="1 2 3 4 5" PAR=3 ATTACKS="valid:1.0 linfM:0.25 explM:0.25 explX:0.25" \
  defence_lab/code/run_round.sh R8_tune_ciciot $TUNE_C $IA \
  gat-at-expl1=model:gat,at:0.25,expl:1 gat-at-expl10=model:gat,at:0.25,expl:10 gat-at-expl100=model:gat,at:0.25,expl:100
SEEDS="1 2 3 4 5" PAR=3 FEATURE_SET=ciciot_cons ATTACKS="valid:1.0 linfM:0.25 explM:0.25" \
  defence_lab/code/run_round.sh R8_cons_ciciot dgsa=model:dgsa-gat $IA
SEEDS="1 2 3 4 5" PAR=3 CONFIG=configs/paper_unsw_v2.yaml FEATURE_SET=unsw SET="epochs=1000 patience=50" \
  ATTACKS="linfM:0.25 explM:0.25 explX:0.25" \
  defence_lab/code/run_round.sh R8_tune_unsw $TUNE_C $IA \
  gat-at-expl1=model:gat,at:0.1,expl:1 gat-at-expl10=model:gat,at:0.1,expl:10 gat-at-expl100=model:gat,at:0.1,expl:100
SEEDS="1 2 3 4 5" PAR=3 CONFIG=configs/paper_unsw_v2.yaml FEATURE_SET=unsw_cons SET="epochs=1000 patience=50" \
  ATTACKS="linfM:0.25 explM:0.25" \
  defence_lab/code/run_round.sh R8_cons_unsw dgsa=model:dgsa-gat $IA
