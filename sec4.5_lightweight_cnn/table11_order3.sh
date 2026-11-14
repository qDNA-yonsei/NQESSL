#!/bin/bash
# Table 11: order-two and order-three readouts of HZ (k2 / k3) and ring ZZ depth 3 (pauli2 / pauli3) on the
# lightweight-CNN encoders of sec4.5_lightweight_cnn/table5_simple_cnn_dim.sh.
#   d = 8, 16: sec4.5_lightweight_cnn/o3_ep_eval.py, probe lr 1e-3 (HZ in closed form; ZZ from the dense 2^d state vector).
#              Results: results/table11/<name>.res, lines "LRRESULT ... order=O ... best_test=..."; the paper reports best_test.
#   d = 32, 64: sec4.5_lightweight_cnn/eval_hz_k3.py (HZ) / sec4.5_lightweight_cnn/eval_ring_p3.py (ZZ, light cone), probe lr chosen from {1e-3, 3e-4, 1e-4, 3e-5}
#              by the highest validation accuracy (best_val per lr in the logs); report best test at that lr.
#              Order-two numbers at d = 32, 64: the Table 5 logs. ZZ pauli3 at d = 64 has 1,143,264 features (~40 GB RAM).
# The CIFAR-10 HZ column and the ZZ cells of CIFAR-10 d = 8, 16, CIFAR-100 d = 16 and STL-10 d = 8, 16 use the encoders of
# sec4.5_lightweight_cnn/table5_part2.sh: sec4.5_lightweight_cnn/table11_order3_part2.sh.
source "$(dirname "$0")/../common/_common.sh"
declare -A DS=( [0-4]=c10_04 [0-9]=c10_09 [0-99]=c100 [stl10]=stl10 )
mkdir -p results/table11/enc
for CK in $(ls ckpt/table5/*/hz_d*/seed*/ep100.pth ckpt/table5/*/zz3_d*/seed*/ep100.pth 2>/dev/null); do
  IFS=/ read _ _ C RUN SEED _ <<< "$CK"
  D=$(sed -E 's/.*_d([0-9]+)_t.*/\1/' <<< "$RUN"); T=${RUN##*_t}; S=${SEED#seed}; M=${RUN%%_d*}
  if [ $D -le 16 ]; then   # o3_ep_eval.py reads dataset, method and d from the encoder file name
    E=results/table11/enc/${DS[$C]}_${M}_d${D}_tau${T}_seed${S}.pth
    ln -sf "$PWD/$CK" $E
    evaluate logs/table11/$C/${RUN}_s$S.log $PY -u sec4.5_lightweight_cnn/o3_ep_eval.py --encoder $E --data ./data --out results/table11 --lrs 1e-3
  elif [ $M = hz ]; then
    evaluate logs/table11/$C/${RUN}_s$S.log $PY -u sec4.5_lightweight_cnn/eval_hz_k3.py --classes $C --dim $D --ckpt $CK --lrs 1e-3 3e-4 1e-4 3e-5
  else
    evaluate logs/table11/$C/${RUN}_s$S.log $PY -u sec4.5_lightweight_cnn/eval_ring_p3.py --model full3 --classes $C --dim $D --ckpt $CK --lrs 1e-3 3e-4 1e-4 3e-5
  fi
done
echo "results: grep -h LRRESULT results/table11/*.res (d <= 16); grep -hE 'RESULT' logs/table11/*/*.log (d >= 32)"
