"""
Table 9: order-two HZ probe with and without centring (self-contained, torch + torchvision only).

Encoder: ResNet-18 (torchvision, no pretrained weights, fc removed) or the simple CNN, + Linear(.., d),
angles y = pi * sigmoid(z) (hz_classical.Encoder; state_dict keys features.* / fc.*).
Data (--dataset): stl10 = STL-10 labelled train split (5,000) / test split (8,000), 96 x 96; c10 = CIFAR-10 (all 10
classes); c100 = CIFAR-100. Clean ToTensor images only, no normalisation, encoder in eval mode, batch 512.
Probe split: stratified 10 % validation of the labelled training images (seed 0), as dim_eval_val.stratified_split
(STL-10: 4,500 fit / 500 val).

Probe (eval_valsplit.probe_split / multi_eval.probe_split_bilinear): torch seed 0 (set_seed) before the classifier is built,
nn.Linear-identical BilinearK2 on the k2 readout (2 d^2 features: (cos y_a, -sin y_a) and all products over pairs a < b),
Adam lr 1e-3, weight decay 1e-6, batch 256, 100 epochs, lr x0.1 after epoch 60 and again after epoch 80, unnormalised
features. Reported: best test accuracy over the 100 epochs (max_test) and the test accuracy at the best-validation epoch.
Variants: A = uncentred k2 probe (as in Table 3), Ac = every k2 feature centred by its fit-split mean.

Usage:
  python3 hz_centering.py --dataset stl10 --data_root ./data --runs runs.txt --out_dir OUT --variants A Ac
      runs.txt: one checkpoint per line:  D SEED TAU CHECKPOINT_PATH   (# comments allowed; TAU is only recorded)
      [--encoder resnet18|simplecnn] [--epochs 100]
  python3 hz_centering.py --table --out_dir OUT      -> summary.csv / summary.md (mean +- population std)
Finished (run, variant) results are skipped, so the command can be re-run after an interruption.
"""
import argparse
import glob
import itertools
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, models, transforms



# ----------------------------------------------------------------------------------------------- model / data
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def simple_cnn_features():
    layers, c_in = [], 3
    for c_out in (16, 32, 64):
        layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        c_in = c_out
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))


class Encoder(nn.Module):
    """hz_classical.Encoder: backbone -> Linear(.., d) -> pi * sigmoid. Returns (y, z)."""

    def __init__(self, dim, arch):
        super().__init__()
        if arch == "simplecnn":
            self.features, width = simple_cnn_features(), 64
        else:
            self.features, width = nn.Sequential(*list(models.resnet18(weights=None).children())[:-1]), 512
        self.fc = nn.Linear(width, dim, bias=True)

    def forward(self, x):
        z = self.fc(self.features(x).flatten(1))
        return torch.sigmoid(z) * np.pi, z


def labelled(dataset, root, train):
    tt = transforms.ToTensor()
    if dataset == "stl10":
        return datasets.STL10(root, split="train" if train else "test", transform=tt, download=False)
    cls = datasets.CIFAR100 if dataset == "c100" else datasets.CIFAR10
    return cls(root, train=train, transform=tt, download=False)


@torch.no_grad()
def encoder_outputs(encoder, ds, device, workers):
    encoder.eval()
    ys, zs, ls = [], [], []
    for img, lab in DataLoader(ds, batch_size=512, shuffle=False, num_workers=workers):
        y, z = encoder(img.to(device))
        ys.append(y.double().cpu()); zs.append(z.double().cpu()); ls.append(lab)
    return torch.cat(ys), torch.cat(zs), torch.cat(ls)


def stratified_split(labels, fraction=0.1, seed=0):
    g = torch.Generator().manual_seed(seed)
    val = []
    for c in labels.unique():
        idx = (labels == c).nonzero().flatten()
        val.append(idx[torch.randperm(len(idx), generator=g)[:int(round(len(idx) * fraction))]])
    val = torch.cat(val)
    mask = torch.ones(len(labels), dtype=torch.bool)
    mask[val] = False
    return mask.nonzero().flatten(), val


# ----------------------------------------------------------------------------------------------- probe
class BilinearK2(nn.Module):
    """multi_eval.BilinearK2: linear classifier on the k2 readout without materialising the 2 d^2 features."""

    def __init__(self, d, num_classes):
        super().__init__()
        self.d = d
        self.linear = nn.Linear(2 * d + 4 * d * (d - 1) // 2, num_classes)
        a, b = torch.tensor(list(itertools.combinations(range(d), 2)), dtype=torch.long).reshape(-1, 2).T
        i, j = torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 0, 1])
        self.register_buffer("rows", (2 * a[:, None] + i).flatten())
        self.register_buffer("cols", (2 * b[:, None] + j).flatten())

    def pair_matrix(self):
        W = self.linear.weight
        c = torch.arange(W.shape[0], device=W.device)[:, None]
        return W.new_zeros(W.shape[0], 2 * self.d, 2 * self.d).index_put((c, self.rows[None], self.cols[None]), W[:, 2 * self.d:])

    def forward(self, y):
        y = y.double()
        v = torch.stack([torch.cos(y), -torch.sin(y)], dim=-1).flatten(1).float()
        W = self.linear.weight
        return v @ W[:, :2 * self.d].T + self.linear.bias + torch.einsum("bi,cij,bj->bc", v, self.pair_matrix(), v)


class BilinearK2Centred(BilinearK2):
    """BilinearK2 on centred features f - mu (fit-split means)."""

    def __init__(self, d, num_classes, y_fit):
        super().__init__(d, num_classes)
        v = torch.stack([torch.cos(y_fit.double()), -torch.sin(y_fit.double())], dim=-1).flatten(1)
        self.register_buffer("mu1", v.mean(0).float())
        self.register_buffer("M", (v.T @ v / len(v)).float())

    def forward(self, y):
        W = self.linear.weight
        return super().forward(y) - (W[:, :2 * self.d] @ self.mu1 + (self.pair_matrix() * self.M).sum((1, 2)))


def accuracy(clf, x, lab, device):
    with torch.no_grad():
        pred = torch.cat([clf(x[i:i + 4096].to(device)).argmax(1).cpu() for i in range(0, len(x), 4096)])
    return 100 * (pred == lab).float().mean().item()


def probe(clf, x_fit, l_fit, x_val, l_val, x_te, l_te, epochs, device):
    opt = optim.Adam(clf.parameters(), lr=1e-3, weight_decay=1e-6)
    loader = DataLoader(TensorDataset(x_fit, l_fit), batch_size=256, shuffle=True)
    cur = {"train_loss": [], "val": [], "test": []}
    for epoch in range(1, epochs + 1):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * (0.1 if epoch > 0.6 * epochs else 1) * (0.1 if epoch > 0.8 * epochs else 1)
        clf.train()
        tot, nb = 0.0, 0
        for x, yb in loader:
            loss = nn.functional.cross_entropy(clf(x.to(device)), yb.to(device))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        clf.eval()
        cur["train_loss"].append(tot / nb)
        cur["val"].append(accuracy(clf, x_val, l_val, device))
        cur["test"].append(accuracy(clf, x_te, l_te, device))
    be = max(range(epochs), key=lambda i: (cur["val"][i], -i))
    return {"max_test": max(cur["test"]), "best_val": cur["val"][be], "test_at_best_val": cur["test"][be],
            "best_val_epoch": be + 1, "final_val": cur["val"][-1], "final_test": cur["test"][-1], "curves": cur}


# ----------------------------------------------------------------------------------------------- driver
def run(args, d, seed, tau, ckpt, device, workers):
    tag = f"d{d}_s{seed}"
    path = os.path.join(args.out_dir, tag + ".json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    if all(v in res.get("probes", {}) for v in args.variants):
        print(tag, "done"); return
    encoder = Encoder(d, args.encoder).to(device)
    encoder.load_state_dict(torch.load(ckpt, map_location=device))
    y_tr, z_tr, l_tr = encoder_outputs(encoder, labelled(args.dataset, args.data_root, True), device, workers)
    y_te, _, l_te = encoder_outputs(encoder, labelled(args.dataset, args.data_root, False), device, workers)
    fit, val = stratified_split(l_tr)
    res = res or {"d": d, "seed": seed, "tau": tau, "ckpt": ckpt, "dataset": args.dataset, "encoder": args.encoder,
                  "n_fit": len(fit), "n_val": len(val), "n_test": len(l_te), "probes": {}}
    ncls = int(l_tr.max()) + 1
    for var in args.variants:
        if var in res["probes"]:
            continue
        S = torch.arange(d)
        x_tr, x_te = y_tr[:, S], y_te[:, S]
        set_seed(0)
        clf = (BilinearK2Centred(len(S), ncls, x_tr[fit]) if var == "Ac" else BilinearK2(len(S), ncls)).to(device)
        t0 = time.time()
        r = probe(clf, x_tr[fit], l_tr[fit], x_tr[val], l_tr[val], x_te, l_te, args.epochs, device)
        r |= {"m": len(S), "features": 2 * len(S) ** 2, "minutes": (time.time() - t0) / 60}
        res["probes"][var] = r
        print(f"{tag} {var}: m={len(S)} features={2 * len(S) ** 2} max_test={r['max_test']:.2f} "
              f"best_val={r['best_val']:.2f} test@val={r['test_at_best_val']:.2f} ({r['minutes']:.1f} min)", flush=True)
        json.dump(res, open(path, "w"))
    json.dump(res, open(path, "w"))


def table(out_dir):
    R = [json.load(open(p)) for p in glob.glob(os.path.join(out_dir, "d*_s*.json"))]
    f = lambda x: f"{np.mean(x):.2f} ± {np.std(x):.2f}" if x else "missing"
    rows = []
    for d in sorted({r["d"] for r in R}):
        rs = [r for r in R if r["d"] == d]
        g = lambda var, k: [r["probes"][var][k] for r in rs if var in r["probes"]]
        rows.append([d, " ".join(sorted({str(r["tau"]) for r in rs})), len(rs), f(g("A", "max_test")), f(g("Ac", "max_test")),
                     f(g("A", "test_at_best_val")), f(g("Ac", "test_at_best_val"))])
    hdr = ["d", "tau", "seeds", "uncentred (A): best test %", "centred (Ac): best test %",
           "uncentred: test@best val", "centred: test@best val"]
    with open(os.path.join(out_dir, "summary.csv"), "w") as fh:
        fh.write(",".join(hdr) + "\n" + "\n".join(",".join(f'"{x}"' for x in r) for r in rows) + "\n")
    md = "| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows) + "\n"
    open(os.path.join(out_dir, "summary.md"), "w").write(md)
    print(md)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["stl10", "c10", "c100"], default="stl10")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--runs", help="file with lines: D SEED TAU CHECKPOINT")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--encoder", choices=["resnet18", "simplecnn"], default="resnet18")
    p.add_argument("--variants", nargs="+", default=["A", "Ac"], choices=["A", "Ac"])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--table", action="store_true")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.table:
        table(args.out_dir); return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = int(os.environ.get("NUM_WORKERS", min(8, len(os.sched_getaffinity(0)))))
    for line in open(args.runs):
        line = line.split("#")[0].split()
        if line:
            d, seed, tau, ckpt = int(line[0]), int(line[1]), line[2], line[3]
            if not os.path.exists(ckpt):
                print("MISSING", ckpt); continue
            run(args, d, seed, tau, ckpt, device, workers)
    table(args.out_dir)


if __name__ == "__main__":
    main()
