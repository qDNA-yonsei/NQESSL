#!/bin/bash
# Table 2: SimCLR / QSSL ablation and NQESSL-HZ, ResNet-18, d = 8, CIFAR-10 classes 0-4, 100 epochs.
# simclr_train.py / qssl_train.py take environment variables:
#   PH=1 projection head | CRL=1 MLP representation layer | SIG=1 pi * sigmoid on the encoder output (qssl_train.py: default 1)
#   QNN=1 trainable PQC after the angle embedding (QSSL_FAST_QNN=1: exact torch simulation of the same circuit)
#   QSSL_CLOSED_FORM=1 closed-form expectation values of the QSSL embedding without PQC (identical to the PennyLane circuit)
# tau of each row = the paper's validation choice (column TAU).
# Reported number: best test accuracy over the 100 probe epochs (probe on the 90% split), mean +- population std.
#   The two NQESSL-HZ rows: run sec4.2_embedding_readout/table1_resnet_embeddings.sh (HZ, k2_nz readout) and the no-sigmoid block below.
source "$(dirname "$0")/../common/_common.sh"
E=table2
#      ROW               SCRIPT          TAU  TRAINING ENVIRONMENT                         EVALUATION
ROWS=("simclr_mlp_sig_ph simclr_train.py 0.2  PH=1,CRL=1,SIG=1                            abl:--model,simclr,--crl,--sig"
      "simclr_sig_ph     simclr_train.py 0.5  PH=1,SIG=1                                  abl:--model,simclr,--sig"
      "simclr_ph         simclr_train.py 0.5  PH=1                                        multi:simclr_ph"
      "simclr_mlp_sig    simclr_train.py 0.2  PH=0,CRL=1,SIG=1                            abl:--model,simclr,--crl,--sig"
      "simclr_sig        simclr_train.py 0.2  PH=0,SIG=1                                  abl:--model,simclr,--sig"
      "simclr_noph       simclr_train.py 0.5  PH=0                                        multi:simclr_noph"
      "qssl_orig         qssl_train.py   0.5  QNN=1,PH=1,QSSL_FAST_QNN=1                  orig"
      "qssl_sig_ph       qssl_train.py   0.5  PH=1,SIG=1,QSSL_CLOSED_FORM=1               abl:--model,qssl,--sig"
      "qssl_ph           qssl_train.py   0.5  PH=1,SIG=0,QSSL_CLOSED_FORM=1               abl:--model,qssl"
      "qssl_pqc_sig      qssl_train.py   1.0  PH=0,SIG=1,QNN=1,QSSL_FAST_QNN=1            abl:--model,qssl,--qnn,--sig"
      "qssl_sig          qssl_train.py   1.0  PH=0,SIG=1                                  multi:qssl"
      "qssl_none         qssl_train.py   0.5  PH=0,SIG=0,QSSL_CLOSED_FORM=1               abl:--model,qssl")
for R in "${ROWS[@]}"; do
  read ROW SCRIPT T ENVS EV <<< "$R"
  for S in $SEEDS; do
    D=ckpt/$E/${ROW}_t$T/seed$S
    train $D logs/$E/train/${ROW}_t${T}_s$S.log env ${ENVS//,/ } SEED=$S TEMP=$T CLASSES=0-4 EPOCHS=100 RESUME=1 CKPT_DIR=$D $PY -u $(loc $SCRIPT)
    L=logs/$E/eval/${ROW}_t${T}_s$S.log
    case $EV in
      abl:*)   evaluate $L $PY -u sec4.3_qssl/abl_eval.py $(echo ${EV#abl:} | tr , " ") --ckpt $D/ep100.pth ;;
      multi:*) evaluate $L $PY -u common/multi_eval.py --model ${EV#multi:} --classes 0-4 --ckpt $D/ep100.pth ;;
      orig)    evaluate $L $PY -u sec4.3_qssl/qssl_orig_eval.py --classes 0-4 --ckpt $D/ep100.pth ;;
    esac
  done
done
# NQESSL-HZ without pi * sigmoid (raw encoder outputs are the angles), tau 0.2
for S in $SEEDS; do
  D=ckpt/$E/hz_nosig_t0.2/seed$S
  train $D logs/$E/train/hz_nosig_t0.2_s$S.log $PY -u common/hz_classical.py --dim 8 --classes 0-4 --no_sigmoid --temperature 0.2 --seed $S --mode train --epochs 100 --ckpt_dir $D --resume
  evaluate logs/$E/eval/hz_nosig_t0.2_s$S.log $PY -u common/eval_valsplit.py --kernel HZ --dim 8 --classes 0-4 --no_sigmoid --max_k 2 --ckpt $D/ep100.pth
done
echo "results: grep -hE 'RESULT' logs/$E/eval/*.log"
