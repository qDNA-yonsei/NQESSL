"""Why do HZ angles saturate with ResNet-18 but not with the simple CNN? (CIFAR-10 0-9). Four checkpoint tests:
  1 budget  : negative-pair separation budget. For 2000 test images (two training-augmentation views, seed 1), per-coordinate
              -log cos^2(delta_a / 2) averaged over 20,000 random negative pairs and over the positive pairs; totals, and the number
              of coordinates carrying 50 / 90 % of the negative budget.
  2 traj    : at epochs 0 (fresh), 5, 10, 25, 50, 100 on 5000 clean test images: |u| quantiles, saturated fraction, effective rank
              of y, the input h of the last linear layer (L1 / L2 norm), fc weight-row L2 norms, |bias|.
  3 fate    : coordinates mostly saturated at ep100 (> 50 % of images) vs the others, compared at ep5 by augmentation SNR
              (between-image variance / within-pair variance of y on the views) and class Fisher ratio (between-class / within-class
              variance of y on clean test images).
  4 cause   : for the ep100 saturated coordinates, |bias| vs |mean_x w.h| and std_x(w.h): switched off by the bias, or w.h large for
              every image.
Encoder (state_dict keys features.* / fc.*): ResNet-18 or the simple CNN of any widths, inferred from the checkpoint. Epoch files
epN.pth are read from the checkpoint's directory. Fresh encoder (ep0): seed 0, --init default (PyTorch; hz_classical.Encoder) or
kaiming (Kaiming-normal convs, BN 1 / 0; the init of sec4.5_lightweight_cnn/t2s.py / t2stl.py).
Self-contained (torch, torchvision, numpy). Usage:
  python3 -u diag_sat.py --dim 64 --tau 0.1 --ckpt ckpt_dimc10/HZ_d64_t0.1/seed0/ep100.pth --tag r18_d64_t0.1_s0 [--init kaiming]
  python3 diag_sat.py --summarize results/dimsat
"""
import argparse
import glob
import json
import os
import random
import statistics as st
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

AUG = transforms.Compose([transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),
                          transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
                          transforms.RandomGrayscale(p=0.2), transforms.RandomHorizontalFlip(p=0.5), transforms.ToTensor()])
AUG_STL = transforms.Compose([transforms.RandomResizedCrop(96, scale=(0.2, 1.0)),
                              transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
                              transforms.RandomGrayscale(p=0.2), transforms.RandomHorizontalFlip(p=0.5), transforms.ToTensor()])
SAT_LO, SAT_HI = 0.02 * np.pi, 0.98 * np.pi


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


class Encoder(nn.Module):
    def __init__(self, dim, arch):
        super().__init__()
        if arch == "resnet18":
            self.features = nn.Sequential(*list(models.resnet18(weights=None).children())[:-1]); c = 512
        else:
            layers, c_in = [], 3
            for c_out in arch:
                layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
                c_in = c_out
            self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1)); c = arch[-1]
        self.fc = nn.Linear(c, dim)

    def forward(self, x):                                    # (h, u)
        h = self.features(x).flatten(1)
        return h, self.fc(h)


def read_state(path):
    s = torch.load(path, map_location="cpu")
    for k in ("state_dict", "encoder", "model"):
        if isinstance(s, dict) and isinstance(s.get(k), dict):
            s = s[k]
    s = {k[7:] if k.startswith("module.") else k: v for k, v in s.items()}
    return {k: v for k, v in s.items() if k.startswith(("features.", "fc."))}


def arch_of(state):
    if "features.4.0.conv1.weight" in state:
        return "resnet18"
    return tuple(v.shape[0] for _, v in sorted((int(k.split(".")[1]), v) for k, v in state.items()
                                                if k.startswith("features.") and k.endswith(".weight") and v.dim() == 4))


def load(path, dim, device):
    state = read_state(path); arch = arch_of(state)
    enc = Encoder(dim, arch); enc.load_state_dict(state)
    return enc.to(device).eval(), arch


def fresh(dim, arch, init, device):
    set_seed(0); enc = Encoder(dim, arch)
    if init == "kaiming":
        for m in enc.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1); nn.init.constant_(m.bias, 0)
    return enc.to(device).eval()


@torch.no_grad()
def run(enc, x, device, bs=500):
    hs, us = [], []
    for i in range(0, len(x), bs):
        h, u = enc(x[i:i + bs].to(device)); hs.append(h.double()); us.append(u.double())
    return torch.cat(hs), torch.cat(us)


ang = lambda u: torch.sigmoid(u) * np.pi
sat_mask = lambda y: (y < SAT_LO) | (y > SAT_HI)


def eff_rank(F):
    F = F - F.mean(0); ev = torch.linalg.eigvalsh(F.T @ F / (len(F) - 1)).clamp_min(0); p = ev / ev.sum(); p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


def qs(x, q=(0.5, 0.9, 0.99)):
    x = x.flatten().double().cpu()
    if x.numel() > 2_000_000:
        x = x[torch.randperm(x.numel(), generator=torch.Generator().manual_seed(0))[:2_000_000]]
    return {f"q{int(100 * a)}": float(torch.quantile(x, a)) for a in q}


def snr(y1, y2):
    return (((y1 + y2) / 2).var(0) / ((y1 - y2).pow(2).mean(0) / 2).clamp_min(1e-12))


def fisher(y, lab):
    mu = y.mean(0); between = torch.zeros_like(mu); within = torch.zeros_like(mu)
    for c in lab.unique():
        yc = y[lab == c]; between += len(yc) * (yc.mean(0) - mu) ** 2; within += ((yc - yc.mean(0)) ** 2).sum(0)
    return between / within.clamp_min(1e-12)


def traj_stats(enc, xc, device):
    h, u = run(enc, xc, device); y = ang(u)
    W, b = enc.fc.weight.detach().double(), enc.fc.bias.detach().double()
    return {"u_abs": qs(u.abs()), "sat_frac": float(sat_mask(y).double().mean()), "eff_rank_y": eff_rank(y),
            "h_l1": float(h.abs().sum(1).mean()), "h_l2": float(h.norm(dim=1).mean()), "h_dim": h.shape[1],
            "w_row_l2": {"median": float(W.norm(dim=1).median()), "max": float(W.norm(dim=1).max())},
            "bias_abs": {"median": float(b.abs().median()), "max": float(b.abs().max())}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dim", type=int); p.add_argument("--tau", type=float); p.add_argument("--ckpt"); p.add_argument("--tag")
    p.add_argument("--init", choices=["default", "kaiming"], default="default")
    p.add_argument("--data_dir", default="./data"); p.add_argument("--out_dir", default="results/dimsat")
    p.add_argument("--summarize", metavar="DIR")
    p.add_argument("--dataset", choices=["cifar10", "cifar100", "stl10"], default="cifar10")
    a = p.parse_args()
    if a.summarize:
        return summarize(a.summarize)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out_dir, exist_ok=True)
    if a.dataset == "stl10":
        test = datasets.STL10(a.data_dir, split="test", download=False)
    else:
        test = (datasets.CIFAR100 if a.dataset == "cifar100" else datasets.CIFAR10)(a.data_dir, train=False, download=True)
    AUG_ = AUG_STL if a.dataset == "stl10" else AUG
    g = torch.Generator().manual_seed(0)
    idx_c = torch.randperm(len(test), generator=g)[:5000].tolist()
    to_t = transforms.ToTensor()
    xc = torch.stack([to_t(test[i][0]) for i in idx_c]); lab = torch.tensor([test[i][1] for i in idx_c])
    torch.manual_seed(1)
    v1 = torch.stack([AUG_(test[i][0]) for i in idx_c[:2000]]); v2 = torch.stack([AUG_(test[i][0]) for i in idx_c[:2000]])
    enc, arch = load(a.ckpt, a.dim, dev)
    res = {"dataset": a.dataset, "dim": a.dim, "tau": a.tau, "ckpt": a.ckpt, "init": a.init, "arch": arch if arch == "resnet18" else list(arch)}
    # 1 budget (ep100)
    _, u1 = run(enc, v1, dev); _, u2 = run(enc, v2, dev); y1, y2 = ang(u1), ang(u2)
    nl = lambda p_, q_: -torch.cos((p_ - q_) / 2).pow(2).clamp_min(1e-300).log()
    i, j = torch.randint(2000, (20000,), generator=g), torch.randint(2000, (20000,), generator=g); k = i != j
    neg = nl(y1[i[k].to(dev)], y2[j[k].to(dev)]).mean(0); pos = nl(y1, y2).mean(0)
    share = (neg.sort(descending=True).values.cumsum(0) / neg.sum())
    res["budget"] = {"neg_total": float(neg.sum()), "pos_total": float(pos.sum()), "neg_minus_pos": float(neg.sum() - pos.sum()),
                     "n_coords_50": int((share < 0.5).sum()) + 1, "n_coords_90": int((share < 0.9).sum()) + 1,
                     "neg_part_ratio": float(neg.sum() ** 2 / (neg ** 2).sum())}
    # 2 trajectory
    d_ck = os.path.dirname(a.ckpt); traj = {"0": traj_stats(fresh(a.dim, arch, a.init, dev), xc, dev)}
    for e in (5, 10, 25, 50, 100):
        f = os.path.join(d_ck, f"ep{e}.pth")
        if os.path.exists(f):
            traj[str(e)] = traj_stats(load(f, a.dim, dev)[0], xc, dev)
    if "100" not in traj:                                   # final checkpoint not named ep100.pth (e.g. encoders written by the t2*.py pipelines)
        traj["100"] = traj_stats(enc, xc, dev)
    res["traj"] = traj
    # 3 fate (ep100 saturated coords, judged at ep5)
    _, u100 = run(enc, xc, dev); dead = sat_mask(ang(u100)).double().mean(0) > 0.5
    res["fate"] = {"n_dead": int(dead.sum())}
    f5 = os.path.join(d_ck, "ep5.pth")
    if os.path.exists(f5) and 0 < int(dead.sum()) < a.dim:
        e5 = load(f5, a.dim, dev)[0]
        _, w1 = run(e5, v1, dev); _, w2 = run(e5, v2, dev); _, wc = run(e5, xc, dev)
        s, fr = snr(ang(w1), ang(w2)), fisher(ang(wc), lab.to(dev))
        sat5 = sat_mask(ang(wc)).double().mean(0)
        res["fate"].update({f"{name}_{grp}": float(v[m].median()) for name, v in (("snr_ep5", s), ("fisher_ep5", fr), ("satfrac_ep5", sat5))
                            for grp, m in (("dead", dead), ("alive", ~dead))})
    # 4 cause
    if int(dead.sum()):
        h, _ = run(enc, xc, dev); wh = h @ enc.fc.weight.detach().double().T; b = enc.fc.bias.detach().double()
        res["cause"] = {"bias_abs_dead": float(b[dead].abs().median()), "wh_mean_abs_dead": float(wh[:, dead].mean(0).abs().median()),
                        "wh_std_dead": float(wh[:, dead].std(0).median()), "wh_std_alive": float(wh[:, ~dead].std(0).median()) if (~dead).any() else None,
                        "frac_dead_bias_dominant": float((b[dead].abs() > wh[:, dead].mean(0).abs()).double().mean())}
    json.dump(res, open(os.path.join(a.out_dir, a.tag + ".json"), "w"), indent=1)
    t = res["traj"]
    print(a.tag, json.dumps({"budget": res["budget"], "sat_by_epoch": {e: round(v["sat_frac"], 3) for e, v in t.items()},
                             "u_q50_by_epoch": {e: round(v["u_abs"]["q50"], 2) for e, v in t.items()}, "fate": res["fate"], "cause": res.get("cause")}), flush=True)


def summarize(out_dir):
    g = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(out_dir, "*.json"))):
        r = json.load(open(f)); g[(str(r["arch"]), r["dim"], r["tau"])].append(r)
    m = lambda v: f"{st.mean(v):.2f}±{st.pstdev(v):.2f}" if v else "-"
    for (arch, d, t), rs in sorted(g.items()):
        print(f"\n== {arch} d={d} tau={t} n={len(rs)}")
        print("  budget  " + "  ".join(f"{k} {m([r['budget'][k] for r in rs])}" for k in rs[0]["budget"]))
        for e in ("0", "5", "10", "25", "50", "100"):
            rr = [r["traj"][e] for r in rs if e in r["traj"]]
            if rr:
                print(f"  ep{e:>3s}  sat {m([x['sat_frac'] for x in rr])}  |u| q50 {m([x['u_abs']['q50'] for x in rr])} q90 {m([x['u_abs']['q90'] for x in rr])}"
                      f"  rank {m([x['eff_rank_y'] for x in rr])}  |h|1 {m([x['h_l1'] for x in rr])}  |h|2 {m([x['h_l2'] for x in rr])}"
                      f"  |w_row| {m([x['w_row_l2']['median'] for x in rr])}  |b| {m([x['bias_abs']['median'] for x in rr])}")
        fk = sorted({k for r in rs for k in r["fate"]})
        print("  fate    " + "  ".join(f"{k} {m([r['fate'][k] for r in rs if k in r['fate']])}" for k in fk))
        ck = sorted({k for r in rs if r.get("cause") for k in r["cause"] if r["cause"][k] is not None})
        print("  cause   " + "  ".join(f"{k} {m([r['cause'][k] for r in rs if r.get('cause') and r['cause'].get(k) is not None])}" for k in ck))


if __name__ == "__main__":
    main()
