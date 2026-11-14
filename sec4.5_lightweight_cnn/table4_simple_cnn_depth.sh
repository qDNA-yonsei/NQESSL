#!/bin/bash
# Table 4 (and the simple-CNN rows of Figure 6 / Table 13): HZ and ring-ZZ depth 1-6 with the lightweight CNN
# (common/simple_encoder.py), d = 8, CIFAR-10 classes 0-4, 100 epochs, Pauli readouts of order 1-4.
# tau = paper's validation choice. Reported number: best_test_split of the pauli{k}_nz readouts.
source "$(dirname "$0")/../common/_common.sh"
E=table4
#        NAME  KERNEL  TAU
CELLS=("hz     HZ    0.1"
       "zz1    full    0.05"
       "zz2    full2   0.05"
       "zz3    full3   0.1"
       "zz4    full4   0.1"
       "zz5    full5   0.05"
       "zz6    full6   0.1")
for X in "${CELLS[@]}"; do
  read N K T <<< "$X"
  for S in $SEEDS; do
    D=ckpt/$E/${N}_t$T/seed$S
    train $D logs/$E/train/${N}_t${T}_s$S.log $PY -u common/kernel_ssl.py --kernel $K --dim 8 --encoder simplecnn --classes 0-4 --temperature $T --seed $S --epochs 100 --ckpt_dir $D --resume
    evaluate logs/$E/eval/${N}_t${T}_s$S.log $PY -u common/kernel_eval_pauli_nz.py --kernel $K --dim 8 --encoder simplecnn --orders 1 2 3 4 --ckpt $D/ep100.pth
  done
done
echo "results: grep -h VALRESULT logs/$E/eval/*.log   (best_test_split = reported number)"
