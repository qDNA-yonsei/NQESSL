#!/bin/bash
# Appendix I (Tables 22 and 23): noisy simulation of ZZ l = 3, lightweight CNN, d = 8.
#   noisy_ssl.py --grad A --swap destructive --readout_err 0.01: exact noisy density matrices (Pauli channel p1 after every H / RZ,
#     joint two-qubit channel p2 after every CNOT), overlap Tr(rho_i rho_j) from a noisy destructive SWAP test with 1% readout
#     flips and 1024 shots per pair in the forward pass, gradient through the exact noisy mean (straight-through, eq. 32);
#     linear evaluation on 276 Pauli features, each sampled once with 1024 shots and readout factor (1 - 2e)^w.
#     weak = (p1, p2) = (1e-4, 1e-3), strong = (1e-3, 1e-2). Training tau: CIFAR-10 0.1, CIFAR-100 0.1, STL-10 0.2.
#   Table 23 controls: strong noise at tau_c = a tau (0.035, 0.035, 0.069) and noiseless at tau_h = tau / a (0.28, 0.28, 0.58);
#     a = fitted slope of the strong-noise kernel (kernel_shrink.py).
#   Noiseless references: kernel_ssl.py --kernel full3 --encoder simplecnn, d = 8, evaluated with multi_eval.py (pauli2). At the
#     training tau these are the Table 5 cells (ckpt/table5/, shared with sec4.5_lightweight_cnn/table5_simple_cnn_dim.sh).
#   eval_cross.py: refit the probe of each noisy-trained encoder on weak / strong / exact features (Table 22 "Exact features").
#   kernel_shrink.py: K_noisy = c + a F_ideal on 2,000 test images x 2 views per encoder (slopes 0.77-0.80 weak, 0.34-0.35 strong).
#   export_noise_temperature.py: everything in one CSV, results/appI/noise_temperature_all.csv.
# Every run writes its result line (dataset method d tau seed val test_at_val epoch best_test epoch) to results/appI/<name>.res.
# The paper's noiseless references and the encoders behind the noisy runs used the earlier single-file version of this code
# (Kaiming-normal init for the references); the references here come from kernel_ssl.py and differ slightly.
# Options: DATASETS (default "c10_09 c100 stl10"). kernel_shrink.py and the export need all five seeds and all three datasets.
source "$(dirname "$0")/../common/_common.sh"
DATASETS=${DATASETS:-"c10_09 c100 stl10"}
declare -A TAU=([c10_09]=0.1 [c100]=0.1 [stl10]=0.2) TC=([c10_09]=0.035 [c100]=0.035 [stl10]=0.069) TH=([c10_09]=0.28 [c100]=0.28 [stl10]=0.58)
declare -A CDIR=([c10_09]=0-9 [c100]=0-99 [stl10]=stl10)
W=_A_dsw_ro0.01
S=_A_dsw_ro0.01_p0.001_0.01
NOISY="--grad A --swap destructive --readout_err 0.01"
R=results/appI
mkdir -p $R/cross
# noisy EXP RUN SEED NAME ARGS...: noisy_ssl.py train + evaluate, result line in results/appI/NAME.res
noisy() { local e=$1 run=$2 seed=$3 name=$4; shift 4; cell_run $e $C $run $seed noisy_ssl.py "$@" --res $R/$name.res; }
# noiseless EXP TAU SEED: kernel_ssl.py ZZ l = 3 train + multi_eval.py, result line in results/appI/<dataset>_zz3_d8_tau<T>_seed<S>.res
noiseless() {
  local e=$1 t=$2 seed=$3 K=ckpt/$1/$C/zz3_d8_t$2/seed$3 NTR=$([ $C = stl10 ] && echo 100000 || echo 50000)
  train $K logs/$e/train/$C/zz3_d8_t${t}_s$seed.log $PY -u common/kernel_ssl.py --kernel full3 --dim 8 --encoder simplecnn --classes $C \
    --temperature $t --seed $seed --epochs 100 --train_size $NTR --ckpt_dir $K --resume
  local L=logs/appI/eval/$C/zz3_d8_t${t}_s$seed.log
  evaluate $L $PY -u common/multi_eval.py --model nqessl_full3 --classes $C --dim 8 --encoder simplecnn --ckpt $K/ep100.pth --readouts pauli2
  grep -h '^MULTIRESULT' $L | sed -E 's/.*best_val=([0-9.]+) test_at_val=([0-9.]+) best_test=([0-9.]+).*/\1 \2 \3/' |
    awk -v p="$D zz3 8 $t $seed" '{print p, $1, $2, 0, $3, 0}' > $R/${D}_zz3_d8_tau${t}_seed$seed.res
}
for D in $DATASETS; do
  T=${TAU[$D]} C=${CDIR[$D]}
  for SEED in $SEEDS; do
    noiseless table5 $T $SEED
    noisy appI nzz3_weak_d8_t$T $SEED ${D}_nzz3_d8_tau${T}_seed${SEED}$W --dataset $D --temperature $T --seed $SEED $NOISY
    noisy appI nzz3_strong_d8_t$T $SEED ${D}_nzz3_d8_tau${T}_seed${SEED}$S --dataset $D --temperature $T --seed $SEED $NOISY --p1 0.001 --p2 0.01
    noisy appI nzz3_strong_d8_t${TC[$D]} $SEED ${D}_nzz3_d8_tau${TC[$D]}_seed${SEED}$S --dataset $D --temperature ${TC[$D]} --seed $SEED $NOISY --p1 0.001 --p2 0.01
    noiseless appI ${TH[$D]} $SEED
    for X in weak:$W:strong weak:$W:exact strong:$S:weak strong:$S:exact; do
      IFS=: read -r TR SUF FEAT <<< "$X"
      ENC=${D}_nzz3_d8_tau${T}_seed${SEED}$SUF
      evaluate logs/appI/cross/${ENC}__$FEAT.log $PY -u appI_noise/eval_cross.py --encoder $ENC \
        --ckpt ckpt/appI/$C/nzz3_${TR}_d8_t$T/seed$SEED/ep$CELL_EPOCHS.pth --feat $FEAT
    done
  done
done
[ "$DATASETS" = "c10_09 c100 stl10" ] && [ "$SEEDS" = "0 1 2 3 4" ] || { echo "kernel_shrink / export skipped (need all datasets and seeds)"; exit 0; }
for X in "c10_09 0.1" "c100 0.1" "stl10 0.2"; do
  read -r D T <<< "$X"
  [ -f $R/kernel_shrink_${D}_tau$T.csv ] || evaluate logs/appI/kernel_shrink_$D.log $PY -u appI_noise/kernel_shrink.py --dataset $D --tau $T
done
# export_noise_temperature.py reads CIFAR-10 / CIFAR-100 from kernel_shrink.csv and STL-10 from kernel_shrink_stl10_tau0.2.csv
{ cat $R/kernel_shrink_c10_09_tau0.1.csv; tail -n +2 $R/kernel_shrink_c100_tau0.1.csv; } > $R/kernel_shrink.csv
$PY appI_noise/export_noise_temperature.py
