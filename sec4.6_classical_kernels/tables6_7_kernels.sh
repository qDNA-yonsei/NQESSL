#!/bin/bash
# Tables 6 and 7, Poly-2 / Poly-3 / RBF / RFF rows: pretraining + linear evaluation of every cell in kernel_cells.txt.
#   classical_kernels.py --encoder resnet18 | simplecnn, --mode train then --mode eval (RUNRESULT lines).
# Kernels (training similarity, all with k(y, y) = 1): RBF exact Gaussian exp(-gamma |y - y'|^2); RFF cosine of 2 d^2 fixed random
# Fourier features (w ~ N(0, 2 gamma I), b ~ U[0, 2 pi], drawn with the run seed); Poly-p normalised inhomogeneous polynomial
# of u = (y - pi/2) / sqrt(d). Linear evaluation: RBF and RFF on the 2 d^2 unnormalised random Fourier features, Poly-p on its
# exact C(d + p, p) feature map. Same pretraining / probe protocol as the rest of the paper.
# Output: ckpt/tables6_7/<dataset>/<encoder>_<method>_d<D>_t<tau>/seed<S>/ep100.pth, logs/tables6_7/{train,eval}/...
# Reported number: best_test of the RUNRESULT line (best test accuracy over the probe epochs), mean +- population std over 5 seeds.
# Options: CELLS="resnet18" / "simplecnn" / any grep pattern on kernel_cells.txt lines (default: all 48 cells).
source "$(dirname "$0")/../common/_common.sh"
CELLS=${CELLS:-.}
E=tables6_7
declare -A CDIR=( [c10_09]=0-9 [c100]=0-99 [stl10]=stl10 )
cells() { grep -v '^#' "$REPO/sec4.6_classical_kernels/kernel_cells.txt" | grep -E -- "$CELLS" | grep -v '^ *$'; }
while read -r ENC D DIM M T _; do
  for S in $SEEDS; do
    cell_run $E ${CDIR[$D]} ${ENC}_${M}_d${DIM}_t$T $S classical_kernels.py --encoder $ENC --dataset $D --method $M --dim $DIM --temperature $T --seed $S
  done
done < <(cells)
echo "best test per cell (RUNRESULT; mean +- population std over the seeds found):"
while read -r ENC D DIM M T _; do
  summary "$ENC $D d$DIM $M tau$T" logs/$E/eval/${CDIR[$D]}/${ENC}_${M}_d${DIM}_t${T}_s*.log
done < <(cells)
