#!/usr/bin/env bash
# R16 (descriptive, seeds 6-10): supervisor review of the ICCIES draft. See 04_experiments.md R16.
set -euo pipefail
cd "$(dirname "$0")/../.."
B="gat=model:gat sage=model:sage mlp=model:mlp lipgat=model:lipgat gnnguard=model:gnnguard gnnguard-skip=model:gnnguard,skip:1 dgsa=model:dgsa-gat dgsa-skip=model:dgsa-gat,skip:1 ia-nz-skip=model:dgsa-gat,graph:inv,att:inv,tau:nz,skip:1 knnz=model:mlp-knnz,graph:inv"
IA="ia-nz-skip=model:dgsa-gat,graph:inv,att:inv,tau:nz,skip:1"
U="CONFIG=configs/paper_unsw_v2.yaml"
env SEEDS="6 7 8 9 10" PAR=3 FAITH=1 FAITH_K="1 2 3" FEATURE_SET=ciciot_cons ATTACKS="valid:1.0 linfM:0.25 explM:0.25 linf:0.25" \
  defence_lab/code/run_round.sh R16_diag_ciciot $B gat-jac=model:gat,purify:0.01 gat-jac-skip=model:gat,purify:0.01,skip:1 \
  gat-at=model:gat,at:0.25 gat-at-expl=model:gat,at:0.25,expl:1 ia-nz-skip-at=model:dgsa-gat,graph:inv,att:inv,tau:nz,skip:1,at:0.25
env SEEDS="6 7 8 9 10" PAR=3 FAITH=1 FAITH_K="1 2 3" $U FEATURE_SET=unsw_cons SET="epochs=1000 patience=50" \
  ATTACKS="linfM:0.1 linfM:0.25 explM:0.25 linf:0.1" \
  defence_lab/code/run_round.sh R16_diag_unsw $B gat-jac=model:gat,purify:0.1 gat-jac-skip=model:gat,purify:0.1,skip:1 \
  gat-at=model:gat,at:0.1 gat-at-expl=model:gat,at:0.1,expl:100 ia-nz-skip-at=model:dgsa-gat,graph:inv,att:inv,tau:nz,skip:1,at:0.1
env SEEDS="6 7 8 9 10" PAR=3 FAITH=1 FAITH_K="1 2 3" $U FEATURE_SET=unsw_strict SET="epochs=1000 patience=50" \
  ATTACKS="linfM:0.1 linfM:0.25 explM:0.25 linf:0.1" \
  defence_lab/code/run_round.sh R16_strict_unsw $IA ia-nz-skip-at=model:dgsa-gat,graph:inv,att:inv,tau:nz,skip:1,at:0.1 knnz=model:mlp-knnz,graph:inv
env SEEDS="6 7 8 9 10" PAR=3 FAITH=1 FEATURE_SET=ciciot_cons DROP="IAT" ATTACKS="linfM:0.25 explM:0.25" \
  defence_lab/code/run_round.sh R16_noiat_ciciot mlp=model:mlp sage=model:sage gat=model:gat dgsa=model:dgsa-gat $IA
X="dloss dtcpb trans_depth response_body_len is_ftp_login ct_srv_src ct_dst_ltm ct_src_dport_ltm ct_dst_sport_ltm ct_dst_src_ltm ct_ftp_cmd ct_flw_http_mthd ct_src_ltm ct_srv_dst"
export PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for s in 6 7 8 9 10; do
  "${PYTHON:-python3}" -W ignore defence_lab/code/certify.py --dataset unsw --feature-set unsw_cons --tau nz --skip \
    --seed $s --x-cols $X --out defence_lab/results/R16_certify_doubt > defence_lab/results/r16_certify_seed$s.log 2>&1 &
  [[ $s == 8 ]] && wait
done
wait
echo "R16 ALL DONE" > defence_lab/results/r16_done.flag
