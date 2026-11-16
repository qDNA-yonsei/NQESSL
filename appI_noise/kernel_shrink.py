"""
Why is STL-10 robust to strong gate noise? Part 1: kernel shrink and feature SNR on the trained noisy encoders.
For each dataset and trained encoder (weak- and strong-noise runs, seeds 0-4): 2,000 test images (200 per class, fixed),
two augmented views each (fixed seed). Kernels on the same (view1_i, view2_j) pairs:
  ideal  : pure-state fidelity (p1 = p2 = 0, ideal SWAP)
  weak   : p1 1e-4, p2 1e-3, noisy destructive SWAP, 1% readout (shot mean)
  strong : p1 1e-3, p2 1e-2, same
Per kernel: mean positive / negative similarity, contrast (pos - neg) / tau = logit gap in NT-Xent.
Fit K_noisy = c + a K_ideal (least squares over all pairs) -> effective temperature tau / a; Spearman(K_noisy, K_ideal).
Feature SNR (test images, no augmentation): per feature, variance of mu across images / mean shot variance (1 - mu^2)/S,
S = 1024; median over the 276 features, for the weak and strong feature models.
Encoders: ckpt/appI/<dataset>/nzz3_{weak,strong}_d8_t<tau>/seed<S>/ep100.pth (noisy_ssl.py --mode train, appendixI_noisy.sh).
Writes results/appI/kernel_shrink.csv, or results/appI/kernel_shrink_<dataset>_tau<tau>.csv with --dataset / --tau.
Usage: python3 kernel_shrink.py [--dataset stl10 --tau 0.2]
"""
import csv
import os
import sys

import numpy as np
import torch
from scipy.stats import spearmanr
from torchvision import transforms

HERE = "results/appI"   # outputs, relative to the repository root
CKPT = "ckpt/appI/{ds}/{model}_d8_t{tau}/seed{seed}/ep100.pth"
DSDIR = {"c10_09": "0-9", "c100": "0-99", "stl10": "stl10"}
from noisyzz import NoisyZZ                       # noqa: E402
from cnn_base import Encoder, augmentation, load      # noqa: E402

dev = torch.device("cuda")
TAU = {"c10_09": "0.1", "c100": "0.1"}   # release: STL-10 tau 0.05 (not in the paper) dropped; STL-10 tau 0.2 via --dataset stl10 --tau 0.2
OUT = "kernel_shrink.csv"
if "--dataset" in sys.argv:                       # one dataset at another training tau
    _d, _t = sys.argv[sys.argv.index("--dataset") + 1], sys.argv[sys.argv.index("--tau") + 1]
    TAU, OUT = {_d: _t}, f"kernel_shrink_{_d}_tau{_t}.csv"
KERN = {"ideal": (0, 0, "ideal", 0.0), "weak": (1e-4, 1e-3, "destructive", 0.01), "strong": (1e-3, 1e-2, "destructive", 0.01)}
MODELS = {k: NoisyZZ(8, 3, p1, p2, torch.complex64, dev, sw, ro) for k, (p1, p2, sw, ro) in KERN.items()}
TRAIN = {"weak": "_A_dsw_ro0.01", "strong": "_A_dsw_ro0.01_p0.001_0.01"}
MODEL = {"weak": "nzz3_weak", "strong": "nzz3_strong"}
N_PER, SHOTS = 200, 1024


def subset(ds_name):
    ds, off = load(ds_name, "test", None)
    labels = np.asarray(ds.labels if hasattr(ds, "labels") else ds.targets) - off   # c10_09 / c100 / stl10: full sets
    rng = np.random.default_rng(20261026)
    ncls = labels.max() + 1
    per = N_PER if ncls <= 10 else 20                  # 2,000 images for every dataset
    idx = np.concatenate([rng.choice(np.where(labels == c)[0], per, replace=False) for c in range(ncls)])
    return ds, idx, labels[idx]


def views(ds_name):
    ds, idx, lab = subset(ds_name)
    aug = augmentation(96 if ds_name == "stl10" else 32)
    torch.manual_seed(1234)
    v1, v2, raw = [], [], []
    for i in idx:
        img = ds[int(i)][0]
        v1.append(aug(img))
        v2.append(aug(img))
        raw.append(transforms.ToTensor()(img))
    return torch.stack(v1), torch.stack(v2), torch.stack(raw), lab


@torch.no_grad()
def encode(enc, x):
    return torch.cat([enc(x[i:i + 500].to(dev)) for i in range(0, len(x), 500)])


@torch.no_grad()
def kernel(m, y1, y2, chunk=250):
    r2 = torch.cat([m.states(y2[i:i + chunk]) for i in range(0, len(y2), chunk)])
    if m.swap == "destructive":
        r2 = torch.cat([m.swap_map(r2[i:i + chunk]) for i in range(0, len(r2), chunk)])
    r2 = r2.reshape(len(r2), -1)
    K = []
    for i in range(0, len(y1), chunk):
        r1 = m.states(y1[i:i + chunk]).reshape(-1, r2.shape[1])
        K.append((r1 @ r2.conj().T).real.double())
    return torch.cat(K)


@torch.no_grad()
def snr(m, y):
    mu = torch.cat([m.pauli_mu(m.states(y[i:i + 250])) * m.feat_scale for i in range(0, len(y), 250)]).double()
    shot_var = ((1 - mu ** 2) / SHOTS).mean(0)
    return (mu.var(0) / shot_var).median().item(), mu.abs().mean().item()


rows = []
for ds_name, tau in TAU.items():
    v1, v2, raw, lab = views(ds_name)
    same = torch.tensor(lab[:, None] == lab[None, :], device=dev)
    eye = torch.eye(len(lab), dtype=torch.bool, device=dev)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(lab) ** 2, 200_000, replace=False)
    for tr, suf in TRAIN.items():
        for seed in range(5):
            name = f"{ds_name}_nzz3_d8_tau{tau}_seed{seed}{suf}"
            enc = Encoder(8, sigmoid=True).to(dev)
            enc.load_state_dict(torch.load(CKPT.format(ds=DSDIR[ds_name], model=MODEL[tr], tau=tau, seed=seed), map_location=dev))
            enc.eval()
            y1, y2, yr = encode(enc, v1), encode(enc, v2), encode(enc, raw)
            K = {k: kernel(m, y1, y2) for k, m in MODELS.items()}
            ki = K["ideal"]
            for k, Kk in K.items():
                pos, nsame, ndiff = Kk[eye].mean().item(), Kk[same & ~eye].mean().item(), Kk[~same].mean().item()
                x, y = ki.flatten(), Kk.flatten()
                a = (((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()).item()
                c = (y.mean() - a * x.mean()).item()
                rho = spearmanr(x.cpu().numpy()[sub], y.cpu().numpy()[sub])[0] if k != "ideal" else 1.0
                row = {"dataset": ds_name, "tau": tau, "trained_with": tr, "seed": seed, "kernel": k,
                       "pos_mean": pos, "neg_same_mean": nsame, "neg_diff_mean": ndiff,
                       "gap_over_tau": (pos - Kk[~eye].mean().item()) / float(tau),
                       "fit_a": a, "fit_c": c, "tau_eff": float(tau) / a, "spearman_vs_ideal": rho}
                if k != "ideal":
                    row["feat_snr_median"], row["feat_absmean"] = snr(MODELS[k], yr)
                rows.append(row)
                print({q: (f"{v:.4f}" if isinstance(v, float) else v) for q, v in row.items()}, flush=True)
keys = list(dict.fromkeys(q for r in rows for q in r))
with open(f"{HERE}/{OUT}", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
