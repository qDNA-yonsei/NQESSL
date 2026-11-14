#!/bin/bash
# Table 5 (lightweight CNN), part 2: the cells produced by the t2*.py pipelines (the rest: table5_simple_cnn_dim.sh), in runs/cnn:
#   CIFAR-10 HZ, d = 8 / 16 / 32 / 64           t2s.py  --method hz,  tau 0.2 / 0.1 / 0.05 / 0.05  (53.28, 59.77, 63.51, 64.76)
#   CIFAR-10 ZZ l = 3, d = 8                     t2z.py  --method zz3, tau 0.1                      (53.18)
#   CIFAR-10 ZZ l = 3, d = 16                    t2z16.py --method zz3, tau 0.1                     (59.04)
#   CIFAR-100 ZZ l = 3, d = 16                   t2z16.py, tau 0.05                                 (28.13)
#   STL-10 ZZ l = 3, d = 8 / 16                  t2z16.py, tau 0.2 / 0.1                            (54.62, 60.17)
# t2s.py: HZ with the closed-form product-state fidelity and its non-zero 2 d^2 order-two readout. t2z.py / t2z16.py: ring ZZ of
# depth 3 as an exact state vector (t2z16 factorises the Hadamard layer so 16 qubits fit), fidelity in NT-Xent, readout = all
# 3 d + 9 C(d, 2) one- and two-qubit Pauli expectations. Both check themselves against PennyLane at start-up.
# Pretraining: Kaiming-normal convolutions, Adam 1e-3 / wd 1e-6, batch 32 (two views encoded separately), 100 epochs; STL-10 on the
# 100k unlabelled images. Linear evaluation: 90/10 stratified split (seed 0), Adam 1e-3, batch 256, 100 epochs.
# results/<name>.res: dataset method d tau seed val test_at_val epoch best_test epoch; the paper reports column 9 (best test).
# tau: chosen on validation accuracy over 0.02 ... 1 (HZ) or 0.05 / 0.1 plus one edge step (ZZ); the grid runs are not repeated here.
# The SimCLR cells of Table 5 were NOT made with this code (t2s.py --method simclr gives different numbers); they come from sec4.5_lightweight_cnn/table5_simple_cnn_dim.sh.
source "$(dirname "$0")/../common/_common_pipeline.sh"
CELLS_T5=(
  "t2s.py c10_09 hz 8 0.2"   "t2s.py c10_09 hz 16 0.1"   "t2s.py c10_09 hz 32 0.05"   "t2s.py c10_09 hz 64 0.05"
  "t2z.py c10_09 zz3 8 0.1"  "t2z16.py c10_09 zz3 16 0.1"
  "t2z16.py c100 zz3 16 0.05"
  "t2z16.py stl10 zz3 8 0.2" "t2z16.py stl10 zz3 16 0.1"
)
rundir cnn
for C in "${CELLS_T5[@]}"; do
  read -r S D M DIM T <<< "$C"
  for SEED in $SEEDS; do
    run ${D}_${M}_d${DIM}_tau${T}_seed${SEED}$TAG $PY -u "$(loc $S)" --dataset $D --method $M --dim $DIM --temperature $T --seed $SEED $SMOKE_ARGS
  done
done
for C in "${CELLS_T5[@]}"; do
  read -r S D M DIM T <<< "$C"
  cat results/${D}_${M}_d${DIM}_tau${T}_seed[0-4]$TAG.res 2>/dev/null |
    awk -v c="$D $M d$DIM tau$T" '{s += $9; q += $9 * $9; n++} END {if (n) {m = s / n; v = q / n - m * m; printf "%-28s %.2f +- %.2f (n=%d)\n", c, m, (v > 0 ? sqrt(v) : 0), n}}'
done
