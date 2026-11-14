#!/bin/bash
# Figure 5 (Appendix B): pretraining up to 1,000 epochs, ResNet-18, d = 8, CIFAR-10 classes 0-4; linear evaluation of the
# checkpoints at the epochs in EVAL_EPOCHS. Fixed tau: NQESSL 0.2, SimCLR 0.5, QSSL 0.5.
# Encoders are saved every 5 epochs up to 400, then every 100 (common/resume_utils.py); runs resume exactly from state_last.pth.
# Probe of this figure (older protocol): linear classifier on all 25,000 labelled training images, best test accuracy over
# 100 probe epochs (nqessl_eval.py / simclr_eval.py / qssl_eval.py print "Best accuracy"; qssl_orig_eval.py: best_test_full).
# Pretraining loss: "Epoch [e/1000], Average Loss" lines of the training logs.
source "$(dirname "$0")/../common/_common.sh"
E=fig5
EVAL_EPOCHS=${EVAL_EPOCHS:-"5 10 25 50 100 150 200 250 300 350 400 500 600 700 800 900 1000"}
export DONE_EPOCH=1000
for S in $SEEDS; do
  for V in HZ full; do                       # NQESSL (HZ) and NQESSL (ZZ, l = 1)
    D=ckpt/$E/nqessl_$V/seed$S
    train $D logs/$E/train/nqessl_${V}_s$S.log $PY -u common/nqessl_fast.py --variant $V --temperature 0.2 --seed $S --classes 0-4 --mode train --epochs 1000 --ckpt_dir $D --resume
  done
  for PH in 0 1; do                            # SimCLR without / with projection head
    D=ckpt/$E/simclr_ph$PH/seed$S
    train $D logs/$E/train/simclr_ph${PH}_s$S.log env SEED=$S PH=$PH TEMP=0.5 CLASSES=0-4 EPOCHS=1000 RESUME=1 CKPT_DIR=$D $PY -u common/simclr_train.py
  done
  D=ckpt/$E/qssl_best/seed$S                   # QSSL best variant (angle embedding + sigmoid, no PQC, no projection head)
  train $D logs/$E/train/qssl_best_s$S.log env SEED=$S TEMP=0.5 CLASSES=0-4 EPOCHS=1000 RESUME=1 CKPT_DIR=$D $PY -u sec4.3_qssl/qssl_train.py
  D=ckpt/$E/qssl_orig/seed$S                   # QSSL original (PQC + projection head)
  train $D logs/$E/train/qssl_orig_s$S.log env SEED=$S TEMP=0.5 QNN=1 PH=1 QSSL_FAST_QNN=1 CLASSES=0-4 EPOCHS=1000 RESUME=1 CKPT_DIR=$D $PY -u sec4.3_qssl/qssl_train.py

  for EP in $EVAL_EPOCHS; do
    L=logs/$E/eval
    evaluate $L/nqessl_hz_s${S}_ep$EP.log env CKPT=ckpt/$E/nqessl_hz/seed$S/ep$EP.pth EMB=Z1  $PY -u appB_long_pretraining/nqessl_eval.py
    evaluate $L/nqessl_full_s${S}_ep$EP.log env CKPT=ckpt/$E/nqessl_full/seed$S/ep$EP.pth EMB=ZZ1 $PY -u appB_long_pretraining/nqessl_eval.py
    for PH in 0 1; do evaluate $L/simclr_ph${PH}_s${S}_ep$EP.log env CKPT=ckpt/$E/simclr_ph$PH/seed$S/ep$EP.pth $PY -u appB_long_pretraining/simclr_eval.py; done
    evaluate $L/qssl_best_s${S}_ep$EP.log env CKPT=ckpt/$E/qssl_best/seed$S/ep$EP.pth $PY -u appB_long_pretraining/qssl_eval.py
    evaluate $L/qssl_orig_s${S}_ep$EP.log $PY -u sec4.3_qssl/qssl_orig_eval.py --classes 0-4 --ckpt ckpt/$E/qssl_orig/seed$S/ep$EP.pth
  done
done
echo "results: grep -h 'Best accuracy' logs/$E/eval/*.log; qssl_orig: grep best_test_full"
