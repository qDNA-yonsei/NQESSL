#!/bin/bash
# Table 1 (and Table 10): HZ and ring-ZZ embeddings of depth 1-3, ResNet-18, d = 8, CIFAR-10 classes 0-4, 100 epochs,
# Pauli readouts of order 1-4. tau = the paper's validation choice: HZ 0.2, ZZ l=1 0.2, l=2 0.2, l=3 0.1.
# Reported number: best_test_split (HZ orders 1-3: best_test of the k*_nz readouts), mean +- population std over 5 seeds.
source "$(dirname "$0")/../common/_common.sh"
E=table1
for S in $SEEDS; do
  # pretraining (nqessl_fast.py: closed-form fidelity, checked against PennyLane at start-up)
  D=ckpt/$E/hz_t0.2/seed$S;  train $D logs/$E/train/hz_t0.2_s$S.log  $PY -u common/nqessl_fast.py --variant HZ --temperature 0.2 --seed $S --classes 0-4 --mode train --epochs 100 --ckpt_dir $D --resume
  D=ckpt/$E/zz1_t0.2/seed$S; train $D logs/$E/train/zz1_t0.2_s$S.log $PY -u common/nqessl_fast.py --variant full --temperature 0.2 --seed $S --classes 0-4 --mode train --epochs 100 --ckpt_dir $D --resume
  D=ckpt/$E/zz2_t0.2/seed$S; train $D logs/$E/train/zz2_t0.2_s$S.log $PY -u common/kernel_ssl.py --kernel full2 --dim 8 --encoder resnet18 --classes 0-4 --temperature 0.2 --seed $S --epochs 100 --ckpt_dir $D --resume
  D=ckpt/$E/zz3_t0.1/seed$S; train $D logs/$E/train/zz3_t0.1_s$S.log $PY -u common/kernel_ssl.py --kernel full3 --dim 8 --encoder resnet18 --classes 0-4 --temperature 0.1 --seed $S --epochs 100 --ckpt_dir $D --resume

  # linear evaluation (probe on the 90% split, Adam 1e-3, 100 epochs; best test accuracy over the probe epochs)
  evaluate logs/$E/eval/hz_o123_s$S.log $PY -u common/eval_valsplit.py --kernel HZ --dim 8 --classes 0-4 --max_k 3 --ckpt ckpt/$E/hz_t0.2/seed$S/ep100.pth
  evaluate logs/$E/eval/hz_o4_s$S.log   $PY -u common/kernel_eval_pauli_nz.py --kernel HZ --dim 8 --orders 4 --ckpt ckpt/$E/hz_t0.2/seed$S/ep100.pth
  evaluate logs/$E/eval/zz1_s$S.log $PY -u common/kernel_eval_pauli_nz.py --kernel full  --dim 8 --orders 1 2 3 4 --ckpt ckpt/$E/zz1_t0.2/seed$S/ep100.pth
  evaluate logs/$E/eval/zz2_s$S.log $PY -u common/kernel_eval_pauli_nz.py --kernel full2 --dim 8 --orders 1 2 3 4 --ckpt ckpt/$E/zz2_t0.2/seed$S/ep100.pth
  evaluate logs/$E/eval/zz3_s$S.log $PY -u common/kernel_eval_pauli_nz.py --kernel full3 --dim 8 --orders 1 2 3 4 --ckpt ckpt/$E/zz3_t0.1/seed$S/ep100.pth
done

# Table 10: retained Hilbert-Schmidt variation R_k on the full validation split (2,500 images)
evaluate logs/$E/retention.log $PY -u sec4.2_embedding_readout/analyze_pauli_retention.py --n_images 2500 --out results/table10_retention \
  --ckpt "HZ_d1=ckpt/$E/hz_t0.2/seed{s}/ep100.pth"  --ckpt "fullZZ_d1=ckpt/$E/zz1_t0.2/seed{s}/ep100.pth" \
  --ckpt "fullZZ_d2=ckpt/$E/zz2_t0.2/seed{s}/ep100.pth" --ckpt "fullZZ_d3=ckpt/$E/zz3_t0.1/seed{s}/ep100.pth"
echo "results: grep -h RESULT logs/$E/eval/*.log; Table 10: results/table10_retention/summary.csv"
