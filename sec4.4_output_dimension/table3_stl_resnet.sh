#!/bin/bash
# Table 3, STL-10 rows (ResNet-18, d = 8 ... 512), runs/stl_resnet, t2stl.py:
#   HZ      --method nqessl_hz, tau 0.2 0.2 0.2 0.2 0.1 0.1 for d = 8 16 32 64 128 256. The paper's d = 512 cell is tau 0.1 (chosen
#           on validation), trained by sec4.4_output_dimension/table3_resnet_dim.sh: DATASETS=stl10 DIMS=512
#           bash sec4.4_output_dimension/table3_resnet_dim.sh. It is skipped here.
#   SimCLR  --method simclr (cosine of the raw d-dim output, no sigmoid, no projection head), tau 0.5 0.5 0.5 0.2 0.2 0.2 0.2
# Pretraining on the 100k unlabelled 96 px images: Kaiming-normal convolutions, Adam 1e-3 / wd 1e-6, batch 32, 100 epochs, the
# two views encoded separately. HZ uses the closed-form product state (fidelity prod cos^2, 2 d^2 order-two readout, computed per
# mini-batch for d > 128; checked against a state vector and PennyLane at start-up). Linear evaluation on train 5k (4.5k fit /
# 0.5k validation, stratified seed 0) / test 8k, Adam 1e-3, batch 256, 100 epochs. results/<name>.res column 9 = best test.
# tau: 0.1 / 0.2 plus one edge step (0.05 or 0.5), best validation accuracy (ties: smaller tau).
# The HZ d = 8 encoders were trained with the equivalent t2.py (state-vector fidelity); t2stl.py's closed form gives the same states.
# Options: DIMS (default "8 16 32 64 128 256 512"), METHODS (default "nqessl_hz simclr").
source "$(dirname "$0")/../common/_common_pipeline.sh"
DIMS=${DIMS:-"8 16 32 64 128 256 512"}
METHODS=${METHODS:-"nqessl_hz simclr"}
declare -A TAU=([nqessl_hz_8]=0.2 [nqessl_hz_16]=0.2 [nqessl_hz_32]=0.2 [nqessl_hz_64]=0.2 [nqessl_hz_128]=0.1
                [nqessl_hz_256]=0.1 [nqessl_hz_512]=main
                [simclr_8]=0.5 [simclr_16]=0.5 [simclr_32]=0.5 [simclr_64]=0.2 [simclr_128]=0.2 [simclr_256]=0.2 [simclr_512]=0.2)
rundir stl_resnet
for M in $METHODS; do
  for DIM in $DIMS; do
    T=${TAU[${M}_$DIM]}
    [ "$T" = main ] && { echo "skip stl10 $M d$DIM: the paper's cell (tau 0.1) comes from sec4.4_output_dimension/table3_resnet_dim.sh"; continue; }
    for SEED in $SEEDS; do
      run stl10_${M}_d${DIM}_tau${T}_seed${SEED}$TAG $PY -u "$REPO/sec4.4_output_dimension/t2stl.py" --dataset stl10 --method $M --dim $DIM --temperature $T --seed $SEED $SMOKE_ARGS
    done
  done
done
for M in $METHODS; do
  for DIM in $DIMS; do
    T=${TAU[${M}_$DIM]}; [ "$T" = main ] && continue
    cat results/stl10_${M}_d${DIM}_tau${T}_seed[0-4]$TAG.res 2>/dev/null |
      awk -v c="stl10 $M d$DIM tau$T" '{s += $9; q += $9 * $9; n++} END {if (n) {m = s / n; v = q / n - m * m; printf "%-32s %.2f +- %.2f (n=%d)\n", c, m, (v > 0 ? sqrt(v) : 0), n}}'
  done
done
