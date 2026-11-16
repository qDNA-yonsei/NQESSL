"""Linear evaluation with the k3 readout of HZ at any d; protocol of multi_eval.py (validation split, Adam 1e-3, wd 1e-6, batch 256, 100 epochs,
lr x0.1 at 60/80). The features are computed per batch on the GPU from the encoder outputs, so d = 64 (341,504 features) needs no feature matrix in memory.
Usage: eval_hz_k3.py --classes 0-99|stl10|0-9|0-4 --dim D --ckpt CK [--lrs 3e-4 1e-4] [--expect_val V --expect_test T]: exit 1 when the first lr differs from an existing k3 log by more than 0.3."""
import argparse, itertools, os, sys

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

import nqessl_fast as nf
import hz_classical as nc
from dim_eval_val import stratified_split, VAL_FRACTION, SPLIT_SEED
from multi_eval import probe_split_bilinear


class HZk3Linear(nn.Module):
    """nn.Linear over hz_eval_k.product_features(y, 3); input: encoder outputs y. Same initialisation and parameters as the explicit probe."""

    def __init__(self, d, num_classes):
        super().__init__()
        for name, m in (("p2", 2), ("p3", 3)):
            self.register_buffer(name, torch.tensor(list(itertools.combinations(range(d), m))).T)
        self.linear = nn.Linear(2 * d + 4 * self.p2.shape[1] + 8 * self.p3.shape[1], num_classes)

    def forward(self, y):
        if not self.training and y.shape[0] > 256:
            return torch.cat([self(y[i:i + 256]) for i in range(0, y.shape[0], 256)])
        with torch.no_grad():
            y = y.double(); v = torch.stack([torch.cos(y), -torch.sin(y)], dim=-1)
            a, b = self.p2; c, e, g = self.p3
            f = torch.cat([v.flatten(1), (v[:, a, :, None] * v[:, b, None, :]).flatten(1),
                           (v[:, c, :, None, None] * v[:, e, None, :, None] * v[:, g, None, None, :]).flatten(1)], 1).float()
        return self.linear(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--classes", required=True); p.add_argument("--dim", type=int, required=True); p.add_argument("--ckpt", required=True); p.add_argument("--eval_epochs", type=int, default=100)
    p.add_argument("--expect_val", type=float); p.add_argument("--expect_test", type=float); p.add_argument("--lrs", type=float, nargs="+", default=[1e-3])
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = int(os.environ.get("NUM_WORKERS", 2))
    encoder = nc.Encoder(a.dim, "simplecnn").to(device)
    encoder.load_state_dict(torch.load(a.ckpt, map_location=device))
    t = transforms.ToTensor()
    y_tr, l_tr = nf.encoder_outputs(encoder, nf.class_subset(nf.cifar(a.classes, True, t), a.classes), device, workers)
    y_te, l_te = nf.encoder_outputs(encoder, nf.class_subset(nf.cifar(a.classes, False, t), a.classes), device, workers)
    tr, va = stratified_split(l_tr, VAL_FRACTION, SPLIT_SEED)
    NC = {"0-4": 5, "0-9": 10, "0-99": 100, "stl10": 10}[a.classes]
    make = lambda: HZk3Linear(a.dim, NC)
    F = make().linear.in_features
    for n, lr in enumerate(a.lrs):
        val, ep, test, fval, ftest, btest = probe_split_bilinear(y_tr[tr], l_tr[tr], y_tr[va], l_tr[va], y_te, l_te, a.dim, NC, a.eval_epochs, device, make_clf=make, lr=lr)
        print(f"MULTIRESULT model=HZ classes={a.classes} dim={a.dim} ckpt={a.ckpt} readout=k3 features={F} best_val={val:.2f} best_test={btest:.2f} final_val={fval:.2f} final_test={ftest:.2f} lr={lr:g} test_at_val={test:.2f}", flush=True)
        if n == 0 and a.expect_val is not None and (abs(val - a.expect_val) > 0.3 or abs(btest - a.expect_test) > 0.3):
            print(f"MISMATCH vs expected val {a.expect_val} test {a.expect_test}", flush=True); sys.exit(1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
