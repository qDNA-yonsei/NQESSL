#!/bin/bash
# Figures 4 and 6: pair-similarity distributions, CIFAR-10, d = 8, tau 0.1 for every model, seed 0.
#   Figure 6 (lightweight CNN): SimCLR (t2s.py, no head), HZ (t2s.py), ZZ l = 1, 2, 3 (t2z.py), Poly-2 / Poly-3 without sigmoid,
#     RBF / RFF with sigmoid, gamma 0.25 (t2k.py --encoder simplecnn)
#   Figure 4 (ResNet-18): Poly-2 / Poly-3 / RBF / RFF without sigmoid, gamma 0.05 (t2k.py --encoder resnet18); the SimCLR / HZ / ZZ panels use
#     ResNet-18 encoders trained with simclr_train.py PH=0, hz_classical.py, kernel_ssl.py
#     --kernel full/full2/full3 at tau 0.1, seed 0. Put them in $R18_ENCODERS_DIR/ckpt/{simclr_noph,hz,zz1,zz2,zz3}_t0.1_s0.pth
#     (default runs/r18_encoders); r18_models.py loads them. Without them the Figure 4 plot is skipped.
# Steps: 1) pretrain the encoders above (seed 0, tau 0.1), 2) two augmented views of the 10,000 test images (seed 1234,
#   runs/figures/views_test.pt), 3) per model: similarities of positive pairs (two views of one image), same-class and
#   different-class negative pairs, histograms (align_unif_*.py -> runs/figures/<family>/out/<model>.pt),
#   4) plot_hist_q_v2.py -> runs/figures/fig_hist_q_tau0.1_v2_y16_c10_d8.{png,pdf} (Fig. 6) and
#   fig_hist_r18_tau0.1_v2_y16_nosig_c10_d8.{png,pdf} (Fig. 4).
source "$(dirname "$0")/../common/_common.sh"
SEED=0
T=0.1
CNN_Q=("t2s.py hz" "t2s.py simclr" "t2z.py zz1" "t2z.py zz2" "t2z.py zz3")
CNN_K=(poly_p2_nosig poly_p3_nosig rbf_g0.25 rff_g0.25)
R18_K=(poly_p2_nosig poly_p3_nosig rbf_g0.05_nosig rff_g0.05_nosig)
( rundir cnn
  for C in "${CNN_Q[@]}"; do read -r S M <<< "$C"
    run c10_09_${M}_d8_tau${T}_seed$SEED $PY -u "$(loc $S)" --dataset c10_09 --method $M --dim 8 --temperature $T --seed $SEED $SMOKE_ARGS
  done ) || exit 1
( rundir ck_cnn
  for M in "${CNN_K[@]}"; do
    run c10_09_${M}_d8_tau${T}_seed$SEED $PY -u "$REPO/sec4.6_classical_kernels/t2k.py" --encoder simplecnn --dataset c10_09 --method $M --dim 8 --temperature $T --seed $SEED $SMOKE_ARGS
  done ) || exit 1
( rundir ck_resnet
  for M in "${R18_K[@]}"; do
    run c10_09_${M}_d8_tau${T}_seed$SEED $PY -u "$REPO/sec4.6_classical_kernels/t2k.py" --encoder resnet18 --dataset c10_09 --method $M --dim 8 --temperature $T --seed $SEED $SMOKE_ARGS
  done ) || exit 1
mkdir -p "$RUNS/figures/logs"
L=$RUNS/figures/logs
an() { echo "+ $*"; "$@" >> "$L/align.log" 2>&1 || { echo "FAILED, see $L/align.log"; exit 1; }; }
for M in "${R18_K[@]}"; do an $PY -u "$REPO/sec5.3_similarity/align_unif_ck.py" resnet18 c10_09_${M}_d8_tau${T}_seed$SEED; done   # also writes views_test.pt
for M in "${CNN_K[@]}"; do an $PY -u "$REPO/sec5.3_similarity/align_unif_ck.py" simplecnn c10_09_${M}_d8_tau${T}_seed$SEED; done
for C in "${CNN_Q[@]}"; do read -r _ M <<< "$C"; an $PY -u "$REPO/sec5.3_similarity/align_unif_q.py" c10_09_${M}_d8_tau${T}_seed$SEED; done
an $PY "$REPO/sec5.3_similarity/plot_hist_q_v2.py" $T y16                                     # Figure 6
HAND=${R18_ENCODERS_DIR:-$RUNS/r18_encoders}
if ls "$HAND"/ckpt/{simclr_noph,hz,zz1,zz2,zz3}_t0.1_s0.pth > /dev/null 2>&1; then
  for M in simclr_noph hz zz1 zz2 zz3; do an $PY -u "$REPO/sec5.3_similarity/align_unif_r.py" $M; done
  an $PY "$REPO/sec5.3_similarity/plot_hist_q_v2.py" $T r18 y16 nosig rbfg0.05 rffg0.05     # Figure 4
else
  echo "Figure 4 skipped: no ResNet-18 SimCLR / HZ / ZZ encoders in $HAND/ckpt (see the header)"
fi
ls "$RUNS"/figures/fig_hist_*
