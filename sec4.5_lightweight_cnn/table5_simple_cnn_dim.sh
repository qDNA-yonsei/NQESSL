#!/bin/bash
# Table 5: SimCLR (no projection head), HZ and ring ZZ depth 3 with the lightweight CNN, d = 8..64,
# CIFAR-10, CIFAR-100, STL-10 (and CIFAR-10 classes 0-4 with DATASETS=0-4), 100 epochs.
# Readouts: HZ order two (2 d^2), ZZ all one- and two-qubit Paulis, SimCLR the raw d-dim output. Reported number: best test
# accuracy over the 100 probe epochs (probe on the 90% split, stratified, seed 0). tau = the paper's validation choice (table below).
#
# Two code paths, each the code that produced the paper's cells:
#   most cells: common/hz_classical.py (HZ), common/kernel_ssl.py --kernel full3 (ZZ; d >= 13 without the 2^d state vector,
#       common/zz_ring.py, exact), common/simclr_train.py (SimCLR), then common/multi_eval.py.
#       Output: ckpt/table5/, logs/table5/ (grep MULTIRESULT; best_test = reported number).
#   cells marked "t2:" below (CIFAR-10 HZ row; ZZ CIFAR-10 d = 8, 16, CIFAR-100 d = 16, STL-10 d = 8, 16): single-file pipelines
#       t2s.py (HZ, closed-form product state), t2z.py (ZZ, d = 8) and t2z16.py (ZZ, d = 16 and STL-10; exact state vector with
#       the Hadamard layer factorised so 16 qubits fit). Kaiming-normal convolutions, batch 32 with the two views encoded
#       separately; both check themselves against PennyLane at start-up. Output: runs/cnn/, results/<name>.res column 9 =
#       best test. SMOKE=1 runs these cells as a quick test under runs_smoke/.
#       Paper values: CIFAR-10 HZ 53.28 / 59.77 / 63.51 / 64.76; ZZ CIFAR-10 53.18 / 59.04; CIFAR-100 d = 16 28.13;
#       STL-10 54.62 / 60.17. (t2s.py --method simclr exists but did not produce the SimCLR row.)
# Options: DATASETS, DIMS, MODELS (subset of "hz zz3 simclr"); TAU_OVERRIDE="model:dataset:d:tau ..." runs a cell with the
# given tau on the common/ code path instead.
source "$(dirname "$0")/../common/_common.sh"
E=table5
DATASETS=${DATASETS:-"0-9 0-99 stl10"}
DIMS=${DIMS:-"8 16 32 64"}
#                       d=8   16    32    64
declare -A TAU=( [hz:0-9]="t2:0.2 t2:0.1 t2:0.05 t2:0.05" [hz:0-99]="0.1 0.1 0.05 0.05"    [hz:stl10]="0.1 0.1 0.05 0.05"  [hz:0-4]="0.1 0.05 0.05 0.05"
                 [zz3:0-9]="t2:0.1 t2:0.1 0.05 0.05"     [zz3:0-99]="0.1 t2:0.05 0.05 0.05" [zz3:stl10]="t2:0.2 t2:0.1 0.05 0.05" [zz3:0-4]="0.1 0.05 0.05 0.02"
                 [simclr:0-9]="0.2 0.2 0.1 0.05" [simclr:0-99]="0.2 0.1 0.1 0.05" [simclr:stl10]="0.1 0.2 0.2 0.1" [simclr:0-4]="0.2 0.2 0.1 0.1" )
declare -A DS=( [0-9]=c10_09 [0-99]=c100 [stl10]=stl10 )
ALL=(8 16 32 64)
tau() { for o in $TAU_OVERRIDE; do IFS=: read m c d t <<< "$o"; [ "$m:$c:$d" = "$1:$2:$3" ] && { echo $t; return; }; done
        local -a t=(${TAU[$1:$2]}); for i in "${!ALL[@]}"; do [ "${ALL[$i]}" = "$3" ] && echo "${t[$i]}"; done; }

# cell MODEL DATASET D SEED: train + evaluate one run
cell() {
  local M=$1 C=$2 D=$3 S=$4 T K NTR P
  T=$(tau $M $C $D)
  if [ "${T%%:*}" = t2 ]; then   # t2*.py pipeline cell, in runs/cnn/
    T=${T#t2:}
    P=$([ $M = hz ] && echo t2s.py || { [ $C = 0-9 ] && [ $D = 8 ] && echo t2z.py || echo t2z16.py; })
    ( rundir cnn
      run ${DS[$C]}_${M}_d${D}_tau${T}_seed$S$TAG $PY -u "$REPO/sec4.5_lightweight_cnn/$P" --dataset ${DS[$C]} --method $M --dim $D --temperature $T --seed $S $SMOKE_ARGS ) || exit 1
    return
  fi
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
echo "t2*.py pipeline cells (column 9 = best test; mean +- population std over seeds):"
for C in $DATASETS; do for D in $DIMS; do for M in ${MODELS:-hz zz3 simclr}; do
  T=$(tau $M $C $D); [ "${T%%:*}" = t2 ] || continue; T=${T#t2:}
  summary "$RUNS/cnn/results/${DS[$C]}_${M}_d${D}_tau${T}_seed[0-9]$TAG.res" "${DS[$C]} $M d$D tau$T"
done; done; done
