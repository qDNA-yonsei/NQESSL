#!/bin/bash
# Appendix I (Tables 22 and 23): noisy simulation of ZZ l = 3, lightweight CNN, d = 8, in runs/cnn.
#   t2n.py --grad A --swap destructive --readout_err 0.01: exact noisy density matrices (Pauli channel p1 after every H / RZ,
#     joint two-qubit channel p2 after every CNOT), overlap Tr(rho_i rho_j) from a noisy destructive SWAP test with 1% readout
#     flips and 1024 shots per pair in the forward pass, gradient through the exact noisy mean (straight-through, eq. 32);
#     linear evaluation on 276 Pauli features, each sampled once with 1024 shots and readout factor (1 - 2e)^w.
#     weak = (p1, p2) = (1e-4, 1e-3), strong = (1e-3, 1e-2). Training tau: CIFAR-10 0.1, CIFAR-100 0.1, STL-10 0.2.
#   Table 23 controls: strong noise at tau_c = a tau (0.035, 0.035, 0.069) and noiseless at tau_h = tau / a (0.28, 0.28, 0.58)
#     (t2z16.py, exact ZZ3); a = fitted slope of the strong-noise kernel (kernel_shrink.py).
#   eval_cross.py: refit the probe of each noisy-trained encoder on weak / strong / exact features (Table 22 "Exact features").
#   kernel_shrink.py: K_noisy = c + a F_ideal on 2,000 test images x 2 views per encoder (slopes 0.77-0.80 weak, 0.34-0.35 strong).
#   export_noise_temperature.py: everything in one CSV, why_stl/noise_temperature_all.csv.
# Noiseless references: CIFAR-10 tau 0.1 = the t2z.py run of sec4.5_lightweight_cnn/table5_simple_cnn_dim.sh; CIFAR-100 / STL-10 at the training tau via t2z16.py here.
# Note: Table 22's noiseless CIFAR-100 column (21.14) is the Table 5 value, from sec4.5_lightweight_cnn/table5_simple_cnn_dim.sh; this script's CIFAR-100
# noiseless reference (t2z16.py, tau 0.1) gave 20.60 +- 0.21.
# Options: DATASETS (default "c10_09 c100 stl10"). kernel_shrink.py and the export need all five seeds and all three datasets.
source "$(dirname "$0")/../common/_common.sh"
DATASETS=${DATASETS:-"c10_09 c100 stl10"}
declare -A TAU=([c10_09]=0.1 [c100]=0.1 [stl10]=0.2) TC=([c10_09]=0.035 [c100]=0.035 [stl10]=0.069) TH=([c10_09]=0.28 [c100]=0.28 [stl10]=0.58)
W=_A_dsw_ro0.01
S=_A_dsw_ro0.01_p0.001_0.01
NOISY="--grad A --swap destructive --readout_err 0.01"
rundir cnn
mkdir -p why_stl/cross
for D in $DATASETS; do
  T=${TAU[$D]}
  for SEED in $SEEDS; do
    # noiseless reference (CIFAR-10: t2z.py, as in Table 5; others: t2z16.py)
    NL=$([ $D = c10_09 ] && echo t2z.py || echo t2z16.py)
    run ${D}_zz3_d8_tau${T}_seed$SEED $PY -u "$(loc $NL)" --dataset $D --method zz3 --dim 8 --temperature $T --seed $SEED $SMOKE_ARGS
    run ${D}_nzz3_d8_tau${T}_seed${SEED}$W $PY -u "$REPO/appI_noise/t2n.py" --dataset $D --temperature $T --seed $SEED $NOISY $SMOKE_ARGS
    run ${D}_nzz3_d8_tau${T}_seed${SEED}$S $PY -u "$REPO/appI_noise/t2n.py" --dataset $D --temperature $T --seed $SEED $NOISY --p1 0.001 --p2 0.01 $SMOKE_ARGS
    run ${D}_nzz3_d8_tau${TC[$D]}_seed${SEED}$S $PY -u "$REPO/appI_noise/t2n.py" --dataset $D --temperature ${TC[$D]} --seed $SEED $NOISY --p1 0.001 --p2 0.01 $SMOKE_ARGS
    run ${D}_zz3_d8_tau${TH[$D]}_seed$SEED $PY -u "$REPO/sec4.5_lightweight_cnn/t2z16.py" --dataset $D --method zz3 --dim 8 --temperature ${TH[$D]} --seed $SEED $SMOKE_ARGS
    for E in ${D}_nzz3_d8_tau${T}_seed${SEED}$W:strong ${D}_nzz3_d8_tau${T}_seed${SEED}$W:exact \
             ${D}_nzz3_d8_tau${T}_seed${SEED}$S:weak ${D}_nzz3_d8_tau${T}_seed${SEED}$S:exact; do
      ENC=${E%:*} FEAT=${E#*:}
      [ -f why_stl/cross/${ENC}__feat_$FEAT.res ] && { echo "skip (done): $ENC $FEAT"; continue; }
      echo "+ eval_cross.py $ENC $FEAT"
      $PY -u "$REPO/appI_noise/eval_cross.py" --encoder $ENC --feat $FEAT > logs/cross_${ENC}__$FEAT.log 2>&1 ||
        { echo "FAILED, see $(pwd)/logs/cross_${ENC}__$FEAT.log"; exit 1; }
    done
  done
done
[ "$DATASETS" = "c10_09 c100 stl10" ] && [ "$SEEDS" = "0 1 2 3 4" ] || { echo "kernel_shrink / export skipped (need all datasets and seeds)"; exit 0; }
for C in "c10_09 0.1" "c100 0.1" "stl10 0.2"; do
  read -r D T <<< "$C"
  [ -f why_stl/kernel_shrink_${D}_tau$T.csv ] || $PY -u "$REPO/appI_noise/kernel_shrink.py" --dataset $D --tau $T > logs/kernel_shrink_$D.log 2>&1 ||
    { echo "FAILED, see $(pwd)/logs/kernel_shrink_$D.log"; exit 1; }
done
# export_noise_temperature.py reads CIFAR-10 / CIFAR-100 from kernel_shrink.csv and STL-10 from kernel_shrink_stl10_tau0.2.csv
{ cat why_stl/kernel_shrink_c10_09_tau0.1.csv; tail -n +2 why_stl/kernel_shrink_c100_tau0.1.csv; } > why_stl/kernel_shrink.csv
$PY "$REPO/appI_noise/export_noise_temperature.py"
