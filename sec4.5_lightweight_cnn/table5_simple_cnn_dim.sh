#!/bin/bash
# Table 5: SimCLR (no projection head), HZ and ring ZZ depth 3 with the lightweight CNN, d = 8..64,
# CIFAR-10, CIFAR-100, STL-10 (and CIFAR-10 classes 0-4 with DATASETS=0-4), 100 epochs.
# Readouts: HZ order two (2 d^2), ZZ all one- and two-qubit Paulis, SimCLR the raw d-dim output. Reported number: best test
# accuracy over the 100 probe epochs (probe on the 90% split, stratified, seed 0). tau = the paper's validation choice (table below).
#
# Training: common/hz_classical.py (HZ), common/kernel_ssl.py --kernel full3 (ZZ; d >= 13 without the 2^d state vector,
# common/zz_ring.py, exact), common/simclr_train.py (SimCLR); evaluation: common/multi_eval.py (MULTIRESULT lines).
# Output: ckpt/table5/<dataset>/<model>_d<D>_t<tau>/seed<S>/ep100.pth, logs/table5/{train,eval}/<dataset>/... (best_test = reported).
# The paper's CIFAR-10 HZ row and ZZ cells CIFAR-10 d = 8, 16, CIFAR-100 d = 16, STL-10 d = 8, 16 were produced by earlier
# single-file scripts (Kaiming-normal init); rerun here with the scripts above, they differ slightly from the paper
# (paper: CIFAR-10 HZ 53.28 / 59.77 / 63.51 / 64.76; ZZ CIFAR-10 53.18 / 59.04, CIFAR-100 d = 16 28.13, STL-10 54.62 / 60.17).
# Options: DATASETS, DIMS, MODELS (subset of "hz zz3 simclr"); TAU_OVERRIDE="model:dataset:d:tau ..." runs a cell with another tau.
source "$(dirname "$0")/../common/_common.sh"
E=table5
DATASETS=${DATASETS:-"0-9 0-99 stl10"}
DIMS=${DIMS:-"8 16 32 64"}
#                       d=8   16    32    64
declare -A TAU=( [hz:0-9]="0.2 0.1 0.05 0.05" [hz:0-99]="0.1 0.1 0.05 0.05"    [hz:stl10]="0.1 0.1 0.05 0.05"  [hz:0-4]="0.1 0.05 0.05 0.05"
                 [zz3:0-9]="0.1 0.1 0.05 0.05"     [zz3:0-99]="0.1 0.05 0.05 0.05" [zz3:stl10]="0.2 0.1 0.05 0.05" [zz3:0-4]="0.1 0.05 0.05 0.02"
                 [simclr:0-9]="0.2 0.2 0.1 0.05" [simclr:0-99]="0.2 0.1 0.1 0.05" [simclr:stl10]="0.1 0.2 0.2 0.1" [simclr:0-4]="0.2 0.2 0.1 0.1" )
ALL=(8 16 32 64)
tau() { for o in $TAU_OVERRIDE; do IFS=: read m c d t <<< "$o"; [ "$m:$c:$d" = "$1:$2:$3" ] && { echo $t; return; }; done
        local -a t=(${TAU[$1:$2]}); for i in "${!ALL[@]}"; do [ "${ALL[$i]}" = "$3" ] && echo "${t[$i]}"; done; }

# cell MODEL DATASET D SEED: train + evaluate one run
cell() {
  local M=$1 C=$2 D=$3 S=$4 T K NTR P
  T=$(tau $M $C $D)
  NTR=$([ $C = stl10 ] && echo 100000 || echo 50000)
  K=ckpt/$E/$C/${M}_d${D}_t$T/seed$S; local TL=logs/$E/train/$C/${M}_d${D}_t${T}_s$S.log EL=logs/$E/eval/$C/${M}_d${D}_t${T}_s$S.log
  case $M in
    hz)     train $K $TL $PY -u common/hz_classical.py --dim $D --encoder simplecnn --classes $C --temperature $T --seed $S --mode train --epochs 100 --train_size $NTR --ckpt_dir $K --resume
            evaluate $EL $PY -u common/multi_eval.py --model nqessl_hz --classes $C --dim $D --encoder simplecnn --ckpt $K/ep100.pth --readouts k2 ;;
    zz3)    train $K $TL $PY -u common/kernel_ssl.py --kernel full3 --dim $D --encoder simplecnn --classes $C --temperature $T --seed $S --epochs 100 --train_size $NTR --ckpt_dir $K --resume
            evaluate $EL $PY -u common/multi_eval.py --model nqessl_full3 --classes $C --dim $D --encoder simplecnn --ckpt $K/ep100.pth --readouts pauli2 ;;
    simclr) train $K $TL env SEED=$S PH=0 FEATURE_DIM=$D TEMP=$T CLASSES=$C ENCODER=simplecnn TRAIN_SIZE=$NTR EPOCHS=100 RESUME=1 CKPT_DIR=$K $PY -u common/simclr_train.py
            evaluate $EL $PY -u common/multi_eval.py --model simclr_noph --classes $C --dim $D --encoder simplecnn --ckpt $K/ep100.pth --readouts raw ;;
  esac
}
for C in $DATASETS; do for D in $DIMS; do for S in $SEEDS; do
  for M in ${MODELS:-hz zz3 simclr}; do cell $M $C $D $S; done
done; done; done

echo "results: grep -h MULTIRESULT logs/$E/eval/*/*.log   (best_test = reported number)"
