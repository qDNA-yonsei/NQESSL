#!/bin/bash
# Figures 4 and 6: pair-similarity distributions, CIFAR-10, d = 8, tau 0.1 for every model, seed 0, 100 epochs.
#   Figure 6 (lightweight CNN) and Figure 4 (ResNet-18), each with
#     SimCLR without projection head (simclr_train.py PH=0), HZ (hz_classical.py), ZZ l = 1, 2, 3 (kernel_ssl.py --kernel
#     full / full2 / full3) and the classical kernels (classical_kernels.py): Poly-2 / Poly-3 without sigmoid; RBF / RFF with
#     sigmoid at gamma 0.25 (Figure 6) or without sigmoid at gamma 0.05 (Figure 4).
# Steps: 1) pretrain these encoders into ckpt/figures/0-9/<run>/seed0/, 2) two augmented views of the 10,000 test images
#   (seed 1234, results/figures/views_test.pt), 3) per model: similarities of positive pairs (two views of one image),
#   same-class and different-class negative pairs, histograms (align_unif.py, align_unif_ck.py ->
#   results/figures/<family>/out/<model>.pt), 4) plot_hist_q_v2.py -> results/figures/fig_hist_q_tau0.1_v2_y16_c10_d8.{png,pdf}
#   (Figure 6) and fig_hist_r18_tau0.1_v2_y16_nosig_c10_d8.{png,pdf} (Figure 4).
# The paper's Figure 6 SimCLR / HZ / ZZ panels used encoders of earlier single-file scripts (Kaiming-normal init); the
# encoders trained here give slightly different histograms.
source "$(dirname "$0")/../common/_common.sh"
SEED=0
T=0.1
E=figures
K() { echo ckpt/$E/0-9/$1_d8_t$T/seed$SEED; }   # K RUN: checkpoint folder of a run
CNN_K=(poly_p2_nosig poly_p3_nosig rbf_g0.25 rff_g0.25)
R18_K=(poly_p2_nosig poly_p3_nosig rbf_g0.05_nosig rff_g0.05_nosig)
L=logs/$E

# 1) encoders
for ARCH in simplecnn resnet18; do
  train $(K ${ARCH}_hz) $L/train/${ARCH}_hz.log $PY -u common/hz_classical.py --dim 8 --classes 0-9 --encoder $ARCH --temperature $T --seed $SEED \
    --mode train --epochs 100 --train_size 50000 --ckpt_dir $(K ${ARCH}_hz) --resume
  train $(K ${ARCH}_simclr_noph) $L/train/${ARCH}_simclr_noph.log env SEED=$SEED PH=0 FEATURE_DIM=8 TEMP=$T CLASSES=0-9 ENCODER=$ARCH \
    TRAIN_SIZE=50000 EPOCHS=100 RESUME=1 CKPT_DIR=$(K ${ARCH}_simclr_noph) $PY -u common/simclr_train.py
  for Z in 1 2 3; do
    KER=$([ $Z = 1 ] && echo full || echo full$Z)
    train $(K ${ARCH}_zz$Z) $L/train/${ARCH}_zz$Z.log $PY -u common/kernel_ssl.py --kernel $KER --dim 8 --encoder $ARCH --classes 0-9 \
      --temperature $T --seed $SEED --epochs 100 --train_size 50000 --ckpt_dir $(K ${ARCH}_zz$Z) --resume
  done
done
for M in "${CNN_K[@]}"; do
  cell_train $E 0-9 simplecnn_${M}_d8_t$T $SEED classical_kernels.py --encoder simplecnn --dataset c10_09 --method $M --dim 8 --temperature $T --seed $SEED
done
for M in "${R18_K[@]}"; do
  cell_train $E 0-9 resnet18_${M}_d8_t$T $SEED classical_kernels.py --encoder resnet18 --dataset c10_09 --method $M --dim 8 --temperature $T --seed $SEED
done

# 2) - 4) similarities and plots
mkdir -p $L
an() { echo "+ $*"; "$@" >> "$L/align.log" 2>&1 < /dev/null || { echo "FAILED, see $L/align.log"; exit 1; }; }
for M in "${R18_K[@]}"; do an $PY -u sec5.3_similarity/align_unif_ck.py resnet18 c10_09_${M}_d8_tau${T}_seed$SEED $(K resnet18_$M)/ep$CELL_EPOCHS.pth; done   # also writes views_test.pt
for M in "${CNN_K[@]}"; do an $PY -u sec5.3_similarity/align_unif_ck.py simplecnn c10_09_${M}_d8_tau${T}_seed$SEED $(K simplecnn_$M)/ep$CELL_EPOCHS.pth; done
for ARCH in simplecnn resnet18; do
  for M in simclr_noph hz zz1 zz2 zz3; do an $PY -u sec5.3_similarity/align_unif.py $ARCH $M $(K ${ARCH}_$M)/ep100.pth; done
done
an $PY sec5.3_similarity/plot_hist_q_v2.py $T y16                                     # Figure 6
an $PY sec5.3_similarity/plot_hist_q_v2.py $T r18 y16 nosig rbfg0.05 rffg0.05         # Figure 4
