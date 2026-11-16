#!/bin/bash
# Table 11: order-two and order-three readouts of HZ and ring ZZ depth 3 on the lightweight-CNN encoders of
# sec4.5_lightweight_cnn/table5_simple_cnn_dim.sh (run that first). Two sets of encoders, as in Table 5:
#
# 1) Encoders of the common/ code path (ckpt/table5/):
#   d = 8, 16: o3_ep_eval.py, probe lr 1e-3 (HZ in closed form; ZZ from the dense 2^d state vector).
#              Results: results/table11/<name>.res, lines "LRRESULT ... order=O ... best_test=..."; the paper reports best_test.
#   d = 32, 64: eval_hz_k3.py (HZ) / eval_ring_p3.py (ZZ, light cone), probe lr chosen from {1e-3, 3e-4, 1e-4, 3e-5}
#              by the highest validation accuracy (best_val per lr in the logs); report best test at that lr.
#              Order-two numbers at d = 32, 64: the Table 5 logs. ZZ pauli3 at d = 64 has 1,143,264 features (~40 GB RAM).
#
# 2) Encoders of the t2*.py pipeline cells (runs/cnn/encoders/): ZZ d = 8, 16 on CIFAR-10 (tau 0.1 / 0.1), CIFAR-100 d = 16
#    (tau 0.05), STL-10 (tau 0.2 / 0.1); HZ on CIFAR-10 at every d.
#   d = 8, 16: eval_o3.py, all Pauli strings of weight <= 3 (ZZ: 3 d + 9 C(d,2) + 27 C(d,3), from the state vector's reduced
#              density matrices; HZ: the non-zero 2 d + 4 C(d,2) + 8 C(d,3), closed form), probe lr 1e-3, as t2z16.py.
#              Results: runs/cnn/results/<enc>_r{2,3}.res, column 9 = best test.
#   HZ d = 32, 64 (tau 0.05): o3_lr_eval.py, order three with the probe lr chosen on validation over 1e-3, 3e-4, 1e-4, 3e-5
#              (d = 32 -> 3e-4, d = 64 -> 1e-4). Results: runs/cnn/results_o3_lr/.
source "$(dirname "$0")/../common/_common.sh"

# 1) common/ code path encoders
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

# 2) t2*.py pipeline encoders (runs/cnn/encoders/)
CELLS_O3=("zz3 c10_09 8 0.1" "zz3 c10_09 16 0.1" "zz3 c100 16 0.05" "zz3 stl10 8 0.2" "zz3 stl10 16 0.1" "hz c10_09 8 0.2" "hz c10_09 16 0.1")
EPOCHS_ARG=$([ "${SMOKE:-0}" = 1 ] && echo "--eval_epochs 1")
LRS=$([ "${SMOKE:-0}" = 1 ] && echo "--lrs 1e-3 --epochs 1")
( rundir cnn
  for C in "${CELLS_O3[@]}"; do
    read -r M D DIM T <<< "$C"
    for SEED in $SEEDS; do
      N=${D}_${M}_d${DIM}_tau${T}_seed${SEED}
      [ -f encoders/$N.pth ] || { echo "skip $N: no runs/cnn/encoders/$N.pth (sec4.5_lightweight_cnn/table5_simple_cnn_dim.sh makes it)"; continue; }
      run ${N}_r3 $PY -u "$REPO/sec4.5_lightweight_cnn/eval_o3.py" --method $M --encoder encoders/$N.pth $EPOCHS_ARG
    done
  done
  for C in "32 0.05" "64 0.05"; do
    read -r DIM T <<< "$C"
    for SEED in $SEEDS; do
      N=c10_09_hz_d${DIM}_tau${T}_seed${SEED}
      [ -f encoders/$N.pth ] || { echo "skip $N: no runs/cnn/encoders/$N.pth (sec4.5_lightweight_cnn/table5_simple_cnn_dim.sh makes it)"; continue; }
      echo "+ o3_lr_eval.py $N"
      $PY -u "$REPO/sec4.5_lightweight_cnn/o3_lr_eval.py" --encoder encoders/$N.pth --data ./data --out results_o3_lr $LRS >> logs/o3lr_$N.log 2>&1 ||
        { echo "FAILED, see $(pwd)/logs/o3lr_$N.log"; exit 1; }
    done
  done
  echo "order 2 / order 3 best test of the t2*.py encoders (mean +- population std):"
  for C in "${CELLS_O3[@]}"; do
    read -r M D DIM T <<< "$C"
    for R in 2 3; do summary "results/${D}_${M}_d${DIM}_tau${T}_seed[0-9]_r$R.res" "$D $M d$DIM tau$T order $R"; done
  done
  [ -d results_o3_lr ] && $PY "$REPO/sec4.5_lightweight_cnn/o3_lr_eval.py" --summarize results_o3_lr; true ) || exit 1
