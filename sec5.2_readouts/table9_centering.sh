#!/bin/bash
# Table 9: order-two HZ probe with and without centring, ResNet-18 HZ encoders of sec4.4_output_dimension/table3_resnet_dim.sh, d = 256, 512
# (STL-10 d = 256: runs/stl_resnet/encoders from sec4.4_output_dimension/table3_resnet_dim.sh, t2stl.py).
# Variant A = uncentred k2 probe (as in Table 3), Ac = every k2 feature centred with its probe-fit-split mean.
# Same probe as multi_eval.py (bilinear k2, Adam 1e-3, wd 1e-6, 100 epochs); best test accuracy over the probe epochs.
source "$(dirname "$0")/../common/_common.sh"
declare -A DS=( [0-9]=c10 [0-99]=c100 [stl10]=stl10 )
for C in ${DATASETS:-0-9 0-99 stl10}; do
  RUNS=results/table9/${DS[$C]}_runs.txt; mkdir -p results/table9; : > $RUNS
  for CK in $(ls ckpt/table3/$C/hz_d256_t*/seed*/ep100.pth ckpt/table3/$C/hz_d512_t*/seed*/ep100.pth 2>/dev/null); do
    RUN=$(basename $(dirname $(dirname $CK))); S=$(basename $(dirname $CK)); S=${S#seed}
    D=$(sed -E 's/hz_d([0-9]+)_t.*/\1/' <<< "$RUN"); echo "$D $S ${RUN##*_t} $CK" >> $RUNS
  done
  [ $C = stl10 ] && for CK in $(ls runs/stl_resnet/encoders/stl10_nqessl_hz_d256_tau*_seed*.pth 2>/dev/null); do   # sec4.4_output_dimension/table3_resnet_dim.sh (t2stl.py)
    N=$(basename $CK .pth); echo "256 ${N##*_seed} $(sed -E 's/.*_tau([0-9.]+)_seed.*/\1/' <<< "$N") $CK" >> $RUNS
  done
  [ -s $RUNS ] || { echo "no d=256/512 HZ checkpoints for $C"; continue; }
  evaluate logs/table9/${DS[$C]}.log $PY -u sec5.2_readouts/hz_centering.py --dataset ${DS[$C]} --data_root ./data --runs $RUNS --out_dir results/table9/${DS[$C]} --variants A Ac
  $PY sec5.2_readouts/hz_centering.py --table --out_dir results/table9/${DS[$C]}
done
