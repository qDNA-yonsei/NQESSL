"""
NQESSL with the Z-rotation-only embedding (nqessl_fast.py --variant HZ), implemented classically for any
representation dimension d (= number of qubits).

With |y> = prod_a RZ-phase(y_a) H|0>, every qubit stays in a product state (|0> + exp(-i y_a)|1>)/sqrt(2), so
  fidelity:        |<y|y'>|^2 = prod_a cos^2((y_a - y'_a) / 2)
  Pauli features:  <X_a> = cos(y_a), <Y_a> = -sin(y_a), <Z_a> = 0, and <P_a P_b> = <P_a><P_b>
No 2^d state vector is needed, so d is not limited to a simulable number of qubits.

Training (loop, augmentation, NT-Xent with fidelity / tau, Adam 1e-3, wd 1e-6, batch 32, checkpoints, resume) and
the linear-evaluation protocol are those of nqessl_fast.py; only the embedding is replaced.

Usage:
  python3 -u hz_classical.py --dim 16 --seed 0 --mode train --epochs 400 --ckpt_dir ckpt_dim/HZ_d16/seed0 --resume
  python3 -u hz_classical.py --dim 16 --seed 0 --mode eval --eval_ckpt ckpt_dim/HZ_d16/seed0/ep400.pth --readout_k 1 2
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
from torchvision import models, transforms

import nqessl_fast as nf
from simple_encoder import simple_cnn_features, SIMPLE_CNN_OUT


class ProductEmbedding(nn.Module):
    """Closed form of nqessl_fast.Embedding('HZ') for d qubits."""

    def fidelity(self, y1, y2):
        diff = y1.double().unsqueeze(1) - y2.double().unsqueeze(0)      # (B1, B2, d)
        return torch.cos(diff / 2).pow(2).prod(dim=-1)

    def pauli_features(self, y, k=2):
        """Same features and ordering as nqessl_fast.Embedding.pauli_features for k = 1, 2:
        k=1: 3d values (X, Y, Z per qubit); k=2: + 9 values (XX, XY, ..., ZZ) per qubit pair."""
        assert k in (1, 2), "closed-form features implemented for k = 1, 2"
        y = y.double()
        v = torch.stack([torch.cos(y), -torch.sin(y), torch.zeros_like(y)], dim=-1)   # (B, d, 3)
        feats = [v.flatten(1)]
        if k == 2:
            a, b = torch.triu_indices(y.shape[1], y.shape[1], offset=1, device=y.device)
            feats.append((v[:, a, :, None] * v[:, b, None, :]).flatten(1))
        return torch.cat(feats, 1).float()


class Encoder(nn.Module):
    def __init__(self, dim, arch="resnet18", use_sigmoid=True):
        super().__init__()
        self.use_sigmoid = use_sigmoid          # False: the raw fc outputs are the rotation angles (no pi * sigmoid)
        if arch == "simplecnn":
            self.features = simple_cnn_features()
            self.fc = nn.Linear(SIMPLE_CNN_OUT, dim, bias=True)
        else:
            resnet = models.resnet18(weights=None)
            self.features = nn.Sequential(*list(resnet.children())[:-1])
            self.fc = nn.Linear(512, dim, bias=True)

    def forward(self, x):
        y = self.fc(self.features(x).flatten(1))
        return torch.sigmoid(y) * np.pi if self.use_sigmoid else y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dim", type=int, required=True, help="representation dimension (= number of qubits)")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--ckpt_dir", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--train_size", type=int, default=50000)
    p.add_argument("--classes", choices=["0-9", "0-4", "5-9", "0-99", "stl10"], default="0-4")
    p.add_argument("--encoder", choices=["resnet18", "simplecnn"], default="resnet18")
    p.add_argument("--mode", choices=["train", "eval"], required=True)
    p.add_argument("--no_sigmoid", action="store_true", help="use the raw encoder outputs as angles (no pi * sigmoid)")
    p.add_argument("--eval_ckpt", default=None, help="encoder checkpoint (epE.pth) for --mode eval")
    p.add_argument("--eval_epochs", type=int, default=100)
    p.add_argument("--readout_k", type=int, nargs="+", default=[2])
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = int(os.environ.get("NUM_WORKERS", len(os.sched_getaffinity(0))))
    print(f"HZ classical: dim={args.dim} tau={args.temperature} seed={args.seed} classes={args.classes} "
          f"mode={args.mode} sigmoid={not args.no_sigmoid} device={device} workers={workers}", flush=True)

    nf.set_seed(args.seed)
    encoder, emb = Encoder(args.dim, args.encoder, use_sigmoid=not args.no_sigmoid).to(device), ProductEmbedding().to(device)
    if args.mode == "train":
        nf.pretrain(encoder, emb, args, device, workers)
        return

    # ---------------- linear evaluation (protocol of nqessl_fast.linear_eval) on closed-form Pauli features
    encoder.load_state_dict(torch.load(args.eval_ckpt, map_location=device))
    print(f"Loaded {args.eval_ckpt}")
    to_tensor = transforms.ToTensor()
    y_train, l_train = nf.encoder_outputs(encoder, nf.class_subset(nf.cifar(args.classes, True, to_tensor), args.classes), device, workers)
    y_test, l_test = nf.encoder_outputs(encoder, nf.class_subset(nf.cifar(args.classes, False, to_tensor), args.classes), device, workers)
    num_classes = {"0-9": 10, "0-4": 5, "5-9": 5, "0-99": 100, "stl10": 10}[args.classes]
    for k in args.readout_k:
        start = time.time()
        feats = lambda y: torch.cat([emb.pauli_features(y[i:i + 512], k) for i in range(0, len(y), 512)])
        feat_train, feat_test = TensorDataset(feats(y_train), l_train), TensorDataset(feats(y_test), l_test)
        best_acc, best_epoch = nf.linear_eval(feat_train, feat_test, num_classes, args.eval_epochs, device)
        print(f"RESULT dim={args.dim} seed={args.seed} ckpt={args.eval_ckpt} k={k} features={feat_train.tensors[0].shape[1]} "
              f"best_epoch={best_epoch} acc={best_acc:.2f} ({(time.time() - start) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
