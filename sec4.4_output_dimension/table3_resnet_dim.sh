#!/bin/bash
# Table 3: HZ vs SimCLR (no projection head, no sigmoid) with ResNet-18, d = 8..512, CIFAR-10, CIFAR-100, STL-10, 100 epochs.
# Pretraining on the whole training set (STL-10: the 100,000-image unlabelled split); linear probe on 90% of the labelled
# training set (stratified, seed 0), best test accuracy over the 100 probe epochs. HZ readout: order two (2 d^2 features).
# SimCLR readout: the raw d-dim output. tau per cell = the paper's validation choice (tables below).
#
# Two code paths, each the code that produced the paper's cells:
#   CIFAR-10 / CIFAR-100, and STL-10 HZ at d = 512:
#       hz_classical.py (STL-10 d = 512: hz_kaiming.py, Kaiming-normal convolution init) / simclr_train.py, then multi_eval.py
#       (d >= 128: the parameter-identical bilinear probe --bilinear_k2). Output: ckpt/table3/, logs/table3/.
#   STL-10, all other cells (HZ d = 8..256, SimCLR d = 8..512):
#       t2stl.py, a single-file pipeline (Kaiming-normal convolutions, 96 px images, the two views encoded separately; HZ in
#       closed form, checked against a state vector and PennyLane at start-up). Output: runs/stl_resnet/,
#       results/<name>.res column 9 = best test. SMOKE=1 runs these cells as a quick test under runs_smoke/.
#       (The HZ d = 8 encoders were trained with the equivalent state-vector version; the closed form gives the same states.)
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

# STL-10 cell with t2stl.py, in runs/stl_resnet/ (subshell: the working directory changes)
stl() {  # METHOD DIM TAU
  ( rundir stl_resnet
    for S in $SEEDS; do
      run stl10_$1_d$2_tau$3_seed$S$TAG $PY -u "$REPO/sec4.4_output_dimension/t2stl.py" --dataset stl10 --method $1 --dim $2 --temperature $3 --seed $S $SMOKE_ARGS
    done )
}

for C in $DATASETS; do
  NTR=$([ $C = stl10 ] && echo 100000 || echo 50000)
  for D in $DIMS; do
    T=$(pick "${TAU_HZ[$C]}" $D); TS=$(pick "${TAU_SC[$C]}" $D)
    BIL=$([ $D -ge 128 ] && echo --bilinear_k2)
    if [ $C = stl10 ]; then
      stl simclr $D $TS || exit 1
      [ $D != 512 ] && { stl nqessl_hz $D $T || exit 1; continue; }
    fi
    HZ=common/hz_classical.py; [ $C = stl10 ] && HZ=sec4.4_output_dimension/hz_kaiming.py
    for S in $SEEDS; do
      K=ckpt/$E/$C/hz_d${D}_t$T/seed$S
      train $K logs/$E/train/$C/hz_d${D}_t${T}_s$S.log $PY -u $HZ --dim $D --classes $C --encoder resnet18 --temperature $T --seed $S --mode train --epochs 100 --train_size $NTR --ckpt_dir $K --resume
      evaluate logs/$E/eval/$C/hz_d${D}_t${T}_s$S.log $PY -u common/multi_eval.py --model nqessl_hz --classes $C --dim $D --ckpt $K/ep100.pth --readouts k2 $BIL
      [ $C = stl10 ] && continue   # STL-10 SimCLR ran above with t2stl.py
      K=ckpt/$E/$C/simclr_d${D}_t$TS/seed$S
      train $K logs/$E/train/$C/simclr_d${D}_t${TS}_s$S.log env SEED=$S PH=0 FEATURE_DIM=$D TEMP=$TS CLASSES=$C TRAIN_SIZE=$NTR EPOCHS=100 RESUME=1 CKPT_DIR=$K $PY -u common/simclr_train.py
      evaluate logs/$E/eval/$C/simclr_d${D}_t${TS}_s$S.log $PY -u common/multi_eval.py --model simclr_noph --classes $C --dim $D --ckpt $K/ep100.pth --readouts raw
    done
  done
done

echo "results: grep -h MULTIRESULT logs/$E/eval/*/*.log   (best_test = reported number)"
case " $DATASETS " in *" stl10 "*)
  echo "STL-10 cells from t2stl.py (column 9 = best test; mean +- population std over seeds):"
  for M in nqessl_hz simclr; do
    for D in $DIMS; do
      [ $M = nqessl_hz ] && [ $D = 512 ] && continue
      T=$(pick "${TAU_HZ[stl10]}" $D); [ $M = simclr ] && T=$(pick "${TAU_SC[stl10]}" $D)
      cat "$RUNS"/stl_resnet/results/stl10_${M}_d${D}_tau${T}_seed[0-9]$TAG.res 2>/dev/null |
        awk -v c="stl10 $M d$D tau$T" '{s += $9; q += $9 * $9; n++} END {if (n) {m = s / n; v = q / n - m * m; printf "%-32s %.2f +- %.2f (n=%d)\n", c, m, (v > 0 ? sqrt(v) : 0), n}}'
    done
  done ;;
esac
