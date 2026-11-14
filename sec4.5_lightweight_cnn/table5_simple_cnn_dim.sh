#!/bin/bash
# Table 5: SimCLR (no projection head), HZ and ring ZZ depth 3 with the lightweight CNN, d = 8..64,
# CIFAR-10, CIFAR-100, STL-10 (and CIFAR-10 classes 0-4 with CLASSES=0-4), 100 epochs.
# Readouts: HZ k2 (2 d^2), ZZ pauli2 (all one- and two-qubit Paulis), SimCLR raw d-dim output. Ring ZZ with d >= 13 is
# simulated without the 2^d state vector (common/zz_ring.py, exact). Reported number: best test accuracy over the 100 probe
# epochs (probe on the 90% split). tau = paper's validation choice.
# "p2" cells are produced by sec4.5_lightweight_cnn/table5_part2.sh, the code behind the paper's numbers (CIFAR-10 HZ row; ZZ CIFAR-10 d = 8, 16,
# CIFAR-100 d = 16, STL-10 d = 8, 16). They are skipped here; TAU_OVERRIDE="model:dataset:d:tau ..." runs them with this code.
source "$(dirname "$0")/../common/_common.sh"
E=table5
DATASETS=${DATASETS:-"0-9 0-99 stl10"}
DIMS=${DIMS:-"8 16 32 64"}
# MODELS: subset of "hz zz3 simclr"
#                       d=8   16    32    64
declare -A TAU=( [hz:0-9]="p2 p2 p2 p2"        [hz:0-99]="0.1 0.1 0.05 0.05"  [hz:stl10]="0.1 0.1 0.05 0.05"  [hz:0-4]="0.1 0.05 0.05 0.05"
                 [zz3:0-9]="p2 p2 0.05 0.05"   [zz3:0-99]="0.1 p2 0.05 0.05"   [zz3:stl10]="p2 p2 0.05 0.05" [zz3:0-4]="0.1 0.05 0.05 0.02"
                 [simclr:0-9]="0.2 0.2 0.1 0.05" [simclr:0-99]="0.2 0.1 0.1 0.05" [simclr:stl10]="0.1 0.2 0.2 0.1" [simclr:0-4]="0.2 0.2 0.1 0.1" )
ALL=(8 16 32 64)
tau() { for o in $TAU_OVERRIDE; do IFS=: read m c d t <<< "$o"; [ "$m:$c:$d" = "$1:$2:$3" ] && { echo $t; return; }; done
        local -a t=(${TAU[$1:$2]}); for i in "${!ALL[@]}"; do [ "${ALL[$i]}" = "$3" ] && echo "${t[$i]}"; done; }

# cell MODEL DATASET D SEED: train + evaluate one run (skipped when its tau is "p2")
cell() {
  local M=$1 C=$2 D=$3 S=$4 T K NTR
  T=$(tau $M $C $D); [ "$T" = "p2" ] && { echo "skip $M $C d=$D: produced by sec4.5_lightweight_cnn/table5_part2.sh"; return; }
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
