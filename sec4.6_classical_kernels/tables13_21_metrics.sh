#!/bin/bash
# Tables 13-21: kNN accuracy, Fisher ratio, alignment, uniformity, effective rank and TwoNN intrinsic dimension of the
# downstream representations, d = 8 and 16. Metrics on the full test set.
#
# 1) HZ, ZZ l = 3 and SimCLR rows: encoders of sec4.4_output_dimension/table3_resnet_dim.sh and
#    sec4.5_lightweight_cnn/table5_simple_cnn_dim.sh (common/ code path, ckpt/table3/ and ckpt/table5/), rep_metrics.py.
#    Readouts: HZ prod:2 (= k2, 2 d^2), ZZ pauli:2, SimCLR raw. Output: results/metrics/<table>/<dataset>/<run>_s<seed>.json.
#    ResNet-18 ZZ l = 3 encoders are not produced by the training scripts here; train them with common/kernel_ssl.py
#    --kernel full3 --encoder resnet18 (as in sec4.2_embedding_readout/table1_resnet_embeddings.sh) and add them to the list.
#
# 2) Poly-2 / Poly-3 / RBF / RFF rows: the kernel encoders trained by sec4.6_classical_kernels/tables6_7_kernels.sh (run
#    that first), rep_metrics_ck.py = rep_metrics.py + readout ck:METHOD, the exact feature map each kernel model was
#    linear-evaluated with (RBF / RFF: 2 d^2 random Fourier features built with the run's seed; Poly-p: exact normalised
#    feature map). Output: results/rep_metrics/kernels/<cell>_s<seed>.json, then the table (mean +-
#    population std over seeds) from rep_table.py.
# Options: PARTS (default "1 2"), CELLS as in tables6_7_kernels.sh (part 2).
source "$(dirname "$0")/../common/_common.sh"
PARTS=${PARTS:-"1 2"}

if [[ " $PARTS " == *" 1 "* ]]; then
for CK in $(ls ckpt/table3/*/*_d8_t*/seed*/ep100.pth ckpt/table3/*/*_d16_t*/seed*/ep100.pth \
               ckpt/table5/*/*_d8_t*/seed*/ep100.pth ckpt/table5/*/*_d16_t*/seed*/ep100.pth 2>/dev/null); do
  IFS=/ read _ TAB C RUN SEED _ <<< "$CK"
  D=$(sed -E 's/.*_d([0-9]+)_t.*/\1/' <<< "$RUN"); S=${SEED#seed}
  ENC=$([ $TAB = table3 ] && echo resnet18 || echo simplecnn)
  case $RUN in
    hz_*)     A="--readouts prod:2" ;;
    zz3_*)    A="--kernel $([ $D -le 8 ] && echo full3 || echo ring3) --readouts pauli:2" ;;
    simclr_*) A="--no_sigmoid --readouts raw" ;;
  esac
  OUT=results/metrics/$TAB/$C/${RUN}_s$S.json; mkdir -p $(dirname $OUT)
  evaluate logs/metrics/$TAB/$C/${RUN}_s$S.log $PY -u sec4.6_classical_kernels/rep_metrics.py --ckpt $CK --dim $D --encoder $ENC --classes $C $A --out $OUT
done
fi

if [[ " $PARTS " == *" 2 "* ]]; then
CELLS=${CELLS:-.}
declare -A CDIR=( [c10_09]=0-9 [c100]=0-99 [stl10]=stl10 )
mkdir -p results/rep_metrics/kernels
LIST=results/rep_metrics/rep_list_kernels.txt; : > $LIST
while read -r ENC D DIM M T _; do
  NOSIG=$([[ $M == *_nosig ]] && echo --no_sigmoid)
  NAME=${ENC}_${D}_d${DIM}_${M}
  echo "$NAME" >> $LIST
  for S in $SEEDS; do
    CK=ckpt/tables6_7/${CDIR[$D]}/${ENC}_${M}_d${DIM}_t$T/seed$S/ep$CELL_EPOCHS.pth
    [ -f $CK ] || { echo "missing encoder $CK (run sec4.6_classical_kernels/tables6_7_kernels.sh)"; exit 1; }
    evaluate logs/rep_metrics/kernels/${NAME}_s$S.log $PY -u sec4.6_classical_kernels/rep_metrics_ck.py --ckpt $CK --dim $DIM \
      --encoder $ENC $NOSIG --classes ${CDIR[$D]} --readouts raw ck:${M%_nosig} --out results/rep_metrics/kernels/${NAME}_s$S.json
  done
done < <(grep -v '^#' sec4.6_classical_kernels/kernel_cells.txt | grep -E -- "$CELLS" | grep -v '^ *$')
$PY sec4.6_classical_kernels/rep_table.py kernels
fi
