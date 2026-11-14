#!/bin/bash
# Table 8: K90 of HZ (per-qubit share of the negative-pair -log fidelity) and SimCLR (principal directions of the cosine
# dissimilarity), on the 100-epoch encoders of sec4.4_output_dimension/table3_resnet_dim.sh (ResNet-18) and sec4.5_lightweight_cnn/table5_simple_cnn_dim.sh
# (lightweight CNN). 2,000 test images, two training-augmented views, 20,000 negative pairs (fixed seeds).
# Run after the training scripts; every ep100.pth found under ckpt/table3 and ckpt/table5 is analysed, and the STL-10
# ResNet-18 encoders in runs/stl_resnet/encoders (sec4.4_output_dimension/table3_stl_resnet.sh).
#   HZ:     results/k90/<dataset>/<enc>_d<D>_t<T>_s<S>.json   -> budget.n_coords_90 (K90)
#   SimCLR: results/k90_simclr/<dataset>_<enc>_d<D>_t<T>_s<S>.json -> K90_pca (reported), K90_raw
source "$(dirname "$0")/../common/_common.sh"
declare -A DS=( [0-9]=cifar10 [0-99]=cifar100 [stl10]=stl10 )
for CK in $(ls ckpt/table3/*/*/seed*/ep100.pth ckpt/table5/*/*/seed*/ep100.pth 2>/dev/null); do
  IFS=/ read _ TAB C RUN SEED _ <<< "$CK"
  [ -n "${DS[$C]}" ] || continue
  ENC=$([ $TAB = table3 ] && echo r18 || echo simple)
  M=${RUN%%_d*}; D=$(sed -E 's/.*_d([0-9]+)_t.*/\1/' <<< "$RUN"); T=${RUN##*_t}; S=${SEED#seed}
  case $M in
    hz)     INIT=$([ $C = stl10 ] && [ $ENC = r18 ] && echo kaiming || echo default)
            evaluate logs/k90/${DS[$C]}_${ENC}_${RUN}_s$S.log $PY -u sec5.1_encoder_output/diag_sat.py --dataset ${DS[$C]} --dim $D --tau $T --init $INIT \
              --ckpt $CK --tag ${ENC}_d${D}_t${T}_s$S --out_dir results/k90/${DS[$C]} ;;
    simclr) evaluate logs/k90_simclr/${DS[$C]}_${ENC}_${RUN}_s$S.log $PY -u sec5.1_encoder_output/diag_k90_simclr.py --dataset ${DS[$C]} --dim $D \
              --ckpt $CK --tag ${DS[$C]}_${ENC}_d${D}_t${T}_s$S --out_dir results/k90_simclr ;;
  esac
done
# STL-10 ResNet-18 encoders of sec4.4_output_dimension/table3_stl_resnet.sh (t2stl.py, Kaiming-normal init)
for CK in $(ls runs/stl_resnet/encoders/stl10_*_d*_tau*_seed*.pth 2>/dev/null); do
  N=$(basename $CK .pth); M=$(sed -E 's/stl10_(.*)_d[0-9]+_tau.*/\1/' <<< "$N")
  D=$(sed -E 's/.*_d([0-9]+)_tau.*/\1/' <<< "$N"); T=$(sed -E 's/.*_tau([0-9.]+)_seed.*/\1/' <<< "$N"); S=${N##*_seed}
  case $M in
    nqessl_hz) evaluate logs/k90/stl10_r18_sm_${N}.log $PY -u sec5.1_encoder_output/diag_sat.py --dataset stl10 --dim $D --tau $T --init kaiming \
                   --ckpt $CK --tag r18_d${D}_t${T}_s$S --out_dir results/k90/stl10 ;;
    simclr)      evaluate logs/k90_simclr/stl10_r18_sm_${N}.log $PY -u sec5.1_encoder_output/diag_k90_simclr.py --dataset stl10 --dim $D \
                   --ckpt $CK --tag stl10_r18_d${D}_t${T}_s$S --out_dir results/k90_simclr ;;
  esac
done
for X in results/k90/*/; do echo "== HZ $X"; $PY sec5.1_encoder_output/diag_sat.py --summarize $X | grep -E "^==|budget"; done
echo "== SimCLR"; $PY sec5.1_encoder_output/diag_k90_simclr.py --summarize results/k90_simclr
