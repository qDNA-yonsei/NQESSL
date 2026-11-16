#!/bin/bash
# Table 3: HZ vs SimCLR (no projection head, no sigmoid) with ResNet-18, d = 8..512, CIFAR-10, CIFAR-100, STL-10, 100 epochs.
# Pretraining on the whole training set (STL-10: the 100,000-image unlabelled split); linear probe on 90% of the labelled
# training set (stratified, seed 0), best test accuracy over the 100 probe epochs. HZ readout: order two (2 d^2 features).
# SimCLR readout: the raw d-dim output. tau per cell = the paper's validation choice (tables below).
#
# Training: hz_classical.py (STL-10: hz_kaiming.py, Kaiming-normal convolution init) / simclr_train.py; evaluation:
# multi_eval.py (d >= 128: the parameter-identical bilinear probe --bilinear_k2). Result lines: MULTIRESULT ... best_test=...
# Output: ckpt/table3/<dataset>/<model>_d<D>_t<tau>/seed<S>/ep100.pth, logs/table3/{train,eval}/<dataset>/...
# The paper's STL-10 cells other than HZ d = 512 were produced by an earlier single-file script (Kaiming-normal init for both
# models); rerun here with the scripts above, they differ slightly from the paper.
#
# Select a subset with DATASETS / DIMS, e.g.  DATASETS=0-9 DIMS="8 16" bash sec4.4_output_dimension/table3_resnet_dim.sh
source "$(dirname "$0")/../common/_common.sh"
E=table3
DATASETS=${DATASETS:-"0-9 0-99 stl10"}
DIMS=${DIMS:-"8 16 32 64 128 256 512"}
declare -A TAU_HZ=( [0-9]="0.2 0.1 0.1 0.1 0.1 0.1 0.1"  [0-99]="0.2 0.1 0.1 0.1 0.1 0.1 0.1"  [stl10]="0.2 0.2 0.2 0.2 0.1 0.1 0.1" )
declare -A TAU_SC=( [0-9]="0.5 0.5 0.2 0.2 0.2 0.2 0.2"  [0-99]="0.5 0.2 0.2 0.2 0.2 0.1 0.1"  [stl10]="0.5 0.5 0.5 0.2 0.2 0.2 0.2" )
ALL=(8 16 32 64 128 256 512)
pick() { local -a t=($1); for i in "${!ALL[@]}"; do [ "${ALL[$i]}" = "$2" ] && echo "${t[$i]}"; done; }

for C in $DATASETS; do
  NTR=$([ $C = stl10 ] && echo 100000 || echo 50000)
  for D in $DIMS; do
    T=$(pick "${TAU_HZ[$C]}" $D); TS=$(pick "${TAU_SC[$C]}" $D)
    BIL=$([ $D -ge 128 ] && echo --bilinear_k2)
    HZ=common/hz_classical.py; [ $C = stl10 ] && HZ=sec4.4_output_dimension/hz_kaiming.py
    for S in $SEEDS; do
      K=ckpt/$E/$C/hz_d${D}_t$T/seed$S
      train $K logs/$E/train/$C/hz_d${D}_t${T}_s$S.log $PY -u $HZ --dim $D --classes $C --encoder resnet18 --temperature $T --seed $S --mode train --epochs 100 --train_size $NTR --ckpt_dir $K --resume
      evaluate logs/$E/eval/$C/hz_d${D}_t${T}_s$S.log $PY -u common/multi_eval.py --model nqessl_hz --classes $C --dim $D --ckpt $K/ep100.pth --readouts k2 $BIL
      K=ckpt/$E/$C/simclr_d${D}_t$TS/seed$S
      train $K logs/$E/train/$C/simclr_d${D}_t${TS}_s$S.log env SEED=$S PH=0 FEATURE_DIM=$D TEMP=$TS CLASSES=$C TRAIN_SIZE=$NTR EPOCHS=100 RESUME=1 CKPT_DIR=$K $PY -u common/simclr_train.py
      evaluate logs/$E/eval/$C/simclr_d${D}_t${TS}_s$S.log $PY -u common/multi_eval.py --model simclr_noph --classes $C --dim $D --ckpt $K/ep100.pth --readouts raw
    done
  done
done

echo "results: grep -h MULTIRESULT logs/$E/eval/*/*.log   (best_test = reported number)"
