"""
o3_ep_eval.py: order-2 and order-3 linear evaluation of a frozen simple-CNN encoder at several probe learning rates and training epochs (self-contained, no project imports).
Extends o3_lr_eval.py: ZZ below d = 6L + 1 by the dense state vector (2^d amplitudes), order 2, and an optional _ep{E} in the encoder name.
Why the learning rates: at d >= 32 the order-3 probe overfits at Adam lr 1e-3 (train accuracy far above test) and falls below order 2; lower learning rates remove the drop.
Models: hz  = product state, k3 readout (2d + 4 C(d,2) + 8 C(d,3) features: d=32 41,728; d=64 341,504), computed per batch on the GPU
        zzL = ring ZZ of depth L on d qubits, all 1-, 2- and 3-qubit Pauli expectations (L=3: d=32 138,480; d=64 1,143,264) by the light cone,
              no 2^d state vector, d >= 6L + 1; below that the same features from the dense state (d=8 1,788; d=16 16,248)
Probe: Adam, wd 1e-6, batch 256, 100 epochs, lr x0.1 after epochs 60 and 80, unnormalised features, seed 0, for each lr. Split: 90/10 stratified fit/val of the labelled
training set (seed 0). Learning rate of a cell = highest 5-seed mean validation (--summarize); never choose it on test. best_test = best test accuracy over the probe
epochs, test_at_val = test accuracy at the best validation epoch.
Encoder file name: {dataset}_{method}_d{D}_tau{T}_seed{S}[_ep{E}].pth, dataset in DATASETS, method hz or zzL, state_dict of Encoder below.
Default: order 3 at --lrs, order 2 at --o2_lrs (1e-3 only, the protocol of the order-2 tables).
Requires torch, torchvision, numpy. Results are appended to {out}/{name}.res after each learning rate; a rerun skips the learning rates already there.
Measured per seed, one GPU, 3 learning rates, RTX PRO 5000 / A6000: hz minutes; zz3 CIFAR d=32 about 1-1.5 h, d=64 about 2-4 h; zz3 d=64 needs about 40 GB RAM.
zz3 d=16 (dense): features about 37 min per 30,000 images on an A6000, so about 75 min per CIFAR encoder; d=8 and hz: under a minute; each probe about 30 s at d <= 16.
Check first: lr 1e-3 is in the default grid and must reproduce your existing order-3 result of that encoder.
Usage: python3 -u o3_ep_eval.py --encoder enc/c100_zz3_d8_tau0.1_seed0_ep400.pth --data ./data --out ./results_e400
       python3 o3_ep_eval.py --summarize ./results_e400
"""
import argparse
import glob
import itertools
import os
import random
import re
import statistics as st
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

DATASETS = {  # name: (torchvision dataset, classes)
    "c10_04": ("CIFAR10", range(0, 5)),
    "c10_59": ("CIFAR10", range(5, 10)),
    "c10_09": ("CIFAR10", range(0, 10)),
    "c100": ("CIFAR100", range(0, 100)),
    "stl10": ("STL10", range(0, 10)),
}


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
    def __init__(self, d):
        super().__init__()
        self.features = simple_cnn_features()
        self.fc = nn.Linear(64, d, bias=True)

    def forward(self, x):
        return torch.sigmoid(self.fc(self.features(x).flatten(1))) * np.pi


def load(name, split, transform, root):
    """split: train / test. Returns the dataset restricted to the selected classes and the class offset."""
    kind, classes = DATASETS[name]
    if kind == "STL10":
        return datasets.STL10(root, split=split, transform=transform), 0
    ds = getattr(datasets, kind)(root, train=split != "test", transform=transform)
    if len(classes) < len(ds.classes):
        ds = Subset(ds, [i for i, t in enumerate(ds.targets) if t in classes])
    return ds, classes[0]


def validation_split(labels, frac=0.1, seed=0):
    """Stratified hold-out of the labelled training set; the same split for every run."""
    g = torch.Generator().manual_seed(seed)
    labels = labels.cpu()
    val = []
    for c in labels.unique():
        idx = (labels == c).nonzero().flatten()
        val.append(idx[torch.randperm(len(idx), generator=g)[:round(frac * len(idx))]])
    mask = torch.zeros(len(labels), dtype=torch.bool)
    mask[torch.cat(val)] = True
    return ~mask, mask


@torch.no_grad()
def encode(encoder, name, split, device, workers, root):
    encoder.eval()
    ds, offset = load(name, split, transforms.ToTensor(), root)
    ys, labels = [], []
    for img, label in DataLoader(ds, batch_size=512, shuffle=False, num_workers=workers):
        ys.append(encoder(img.to(device)).double().cpu())
        labels.append(label - offset)
    return torch.cat(ys), torch.cat(labels)


class HZk3Linear(nn.Module):
    """nn.Linear over the k3 (order 3) or k2 (order 2) features of the product state; input: encoder outputs y."""

    def __init__(self, d, num_classes, order=3):
        super().__init__()
        self.order = order
        for name, m in (("p2", 2), ("p3", 3)):
            self.register_buffer(name, torch.tensor(list(itertools.combinations(range(d), m))).T)
        self.linear = nn.Linear(2 * d + 4 * self.p2.shape[1] + (8 * self.p3.shape[1] if order == 3 else 0), num_classes)

    def forward(self, y):
        if not self.training and y.shape[0] > 256:
            return torch.cat([self(y[i:i + 256]) for i in range(0, y.shape[0], 256)])
        with torch.no_grad():
            y = y.double(); v = torch.stack([torch.cos(y), -torch.sin(y)], dim=-1)
            a, b = self.p2; c, e, g = self.p3
            f = [v.flatten(1), (v[:, a, :, None] * v[:, b, None, :]).flatten(1)]
            if self.order == 3:
                f.append((v[:, c, :, None, None] * v[:, e, None, :, None] * v[:, g, None, None, :]).flatten(1))
            f = torch.cat(f, 1).float()
        return self.linear(f)


# Ring ZZ of depth l: |y> = [D(y) H^{(x)n}]^l |0>, D(y) = exp(i sum_a y_a Z_a / 2 + i sum_a c_a Z_a Z_{a+1} / 2), c_a = (pi - y_a)(pi - y_{a+1}), ring pairs.
# Light cone: U^+ P_a U is supported on a - l .. a + l, so expectations factorise across ring gaps > 2l. Only three kinds of values are not products: <P_i>, <P_i Q_{i+d}>
# with d <= 2l and <P_i Q_{i+d1} R_{i+d1+d2}> with d1, d2 <= 2l. Each is computed on the open-chain window from its first qubit - l to its last qubit + l (at most 6l + 1
# qubits). compact() returns these values, 3n + 9 (2l) n + 27 (2l)^2 n per sample; RingPauli3Linear rebuilds the 3n + 9 C(n,2) + 27 C(n,3) features of a batch from them.
def pauli_strings(m, device):
    P1 = torch.tensor([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=torch.complex128, device=device)
    P = P1
    for _ in range(m - 1):
        P = torch.einsum("pij,qkl->pqikjl", P, P1).reshape(P.shape[0] * 3, P.shape[1] * 2, P.shape[2] * 2)
    return P


def wht(psi, L):
    """H^{(x)L} on the last dimension (2^L) of a tensor it may overwrite."""
    shp = psi.shape
    for q in range(L):
        v = psi.view(*shp[:-1], 2 ** q, 2, 2 ** (L - q - 1))
        a, b = v[..., 0, :], v[..., 1, :]
        a.add_(b); b.mul_(-2).add_(a)
    return psi.div_(2 ** (L / 2))


def sizes(n, l):
    return 3 * n, 9 * 2 * l * n, 27 * (2 * l) ** 2 * n


def compact(y, n, l, cdtype=torch.complex64):
    """y (B, n) -> (B, C) float32, layout: singles (i, P), pairs (d, i, PQ), triples (d1, d2, i, PQR)."""
    assert n >= 6 * l + 1, f"pauli3 light-cone readout needs n >= {6 * l + 1}"
    dev = y.device
    t = y.double(); c = (np.pi - t) * (np.pi - t.roll(-1, dims=1))
    B = y.shape[0]
    P = {m: pauli_strings(m, dev).to(cdtype) for m in (1, 2, 3)}
    SITE = torch.tensor([[1., -1.], [1., -1.]], dtype=torch.float64, device=dev)   # z_k
    BOND = torch.tensor([[1., -1.], [-1., 1.]], dtype=torch.float64, device=dev)   # z_{k-1} z_k

    def windows(w):
        """States of the open chains i - l .. i + w + l for every i: (B, n, 2^L), L = w + 2l + 1."""
        L = w + 2 * l + 1
        idx = (torch.arange(n, device=dev).unsqueeze(1) - l + torch.arange(L, device=dev)) % n
        tw, cw = t[:, idx], c[:, idx]
        d = torch.stack([torch.exp(0.5j * tw[..., 0]), torch.exp(-0.5j * tw[..., 0])], -1).to(cdtype)      # (B, n, 2)
        for k in range(1, L):                                                   # append qubit k: factors [z_{k-1}, z_k], fp64 only per site
            e, g = tw[..., k].unsqueeze(-1).unsqueeze(-1), cw[..., k - 1].unsqueeze(-1).unsqueeze(-1)
            f = torch.exp(0.5j * (e * SITE + g * BOND)).to(cdtype)              # (B, n, 2, 2)
            d = (d.view(B, n, -1, 2, 1) * f.unsqueeze(2)).flatten(2)
        psi = d / 2 ** (L / 2)
        for _ in range(l - 1):
            psi = d * wht(psi, L)
        return psi.view(B, n, *([2] * L))

    def expect(psi, offs):
        """Expectations of all Pauli strings on the window positions l + offs: (B, n * 3^m)."""
        m = len(offs)
        src = tuple(l + o + 2 for o in offs)
        v = psi.movedim(src, tuple(range(2, m + 2))).reshape(B, n, 2 ** m, -1)
        rho = v @ v.conj().transpose(-1, -2)
        return torch.einsum("bnij,pji->bnp", rho, P[m]).real.reshape(B, -1).float()

    one = expect(windows(0), (0,))
    pair, tri = [None] * (2 * l), [[None] * (2 * l) for _ in range(2 * l)]
    for w in range(1, 4 * l + 1):                                               # all values of a given width share one window state
        psi = windows(w)
        if w <= 2 * l:
            pair[w - 1] = expect(psi, (0, w))
        for d1 in range(max(1, w - 2 * l), min(w - 1, 2 * l) + 1):
            tri[d1 - 1][w - d1 - 1] = expect(psi, (0, d1, w))
        del psi
    return torch.cat([one] + pair + [x for row in tri for x in row], 1)


def dense_features(y, n, l, k=3):
    """y (B, n) -> all 1- .. k-qubit Pauli expectations from the 2^n amplitudes, the feature order of RingPauli3Linear (B, 3n + 9 C(n,2) + 27 C(n,3))."""
    t = y.double(); c = (np.pi - t) * (np.pi - t.roll(-1, dims=1))
    bits = (torch.arange(2 ** n, device=y.device).unsqueeze(1) >> (n - 1 - torch.arange(n, device=y.device))) & 1
    Z = (1 - 2 * bits).double()
    d = torch.exp(0.5j * (t @ Z.T + c @ (Z * Z.roll(-1, dims=1)).T))
    psi = d / 2 ** (n / 2)
    for _ in range(l - 1):
        psi = d * wht(psi, n)
    psi = psi.reshape(-1, *([2] * n))
    feats = []
    for m in range(1, k + 1):
        P = pauli_strings(m, y.device)
        for q in itertools.combinations(range(n), m):
            v = psi.movedim(tuple(a + 1 for a in q), tuple(range(1, m + 1))).reshape(psi.shape[0], 2 ** m, -1)
            feats.append(torch.einsum("bij,pji->bp", v @ v.conj().transpose(1, 2), P).real)
    return torch.cat(feats, 1).float()


def feature_index(n, l):
    """(F, 3) compact indices of each feature; the value C means 1."""
    n1, n2, n3 = sizes(n, l)
    C = n1 + n2 + n3
    s = lambda a, Pa: 3 * a + Pa
    def p(i, d, Pi, Pj):                                                        # <P_i Q_{i+d}>
        return n1 + 9 * ((d - 1) * n + i) + 3 * Pi + Pj
    def tr(i, d1, d2, Pi, Pj, Pk):                                              # <P_i Q_{i+d1} R_{i+d1+d2}>
        return n1 + n2 + 27 * (((d1 - 1) * 2 * l + d2 - 1) * n + i) + 9 * Pi + 3 * Pj + Pk
    def near(a, b, Pa, Pb):                                                     # ring order: a -> b within 2l?
        d = (b - a) % n
        if d <= 2 * l:
            return p(a, d, Pa, Pb)
        return p(b, n - d, Pb, Pa) if n - d <= 2 * l else None
    rows = [(s(a, P_), C, C) for a in range(n) for P_ in range(3)]
    for a, b in itertools.combinations(range(n), 2):
        for Pa in range(3):
            for Pb in range(3):
                x = near(a, b, Pa, Pb)
                rows.append((x, C, C) if x is not None else (s(a, Pa), s(b, Pb), C))
    for a, b, c in itertools.combinations(range(n), 3):
        q = (a, b, c)
        arcs = [b - a, c - b, n - (c - a)]
        start = next((r for r in range(3) if arcs[r] <= 2 * l and arcs[(r + 1) % 3] <= 2 * l), None)   # connected chain from q[r]
        for Pa in range(3):
            for Pb in range(3):
                for Pc in range(3):
                    Ps = (Pa, Pb, Pc)
                    if start is not None:
                        r0, r1, r2 = start, (start + 1) % 3, (start + 2) % 3
                        rows.append((tr(q[r0], arcs[r0], arcs[r1], Ps[r0], Ps[r1], Ps[r2]), C, C))
                        continue
                    x = near(a, b, Pa, Pb)                                      # at most one near pair (else connected)
                    if x is not None:
                        rows.append((x, s(c, Pc), C)); continue
                    x = near(b, c, Pb, Pc)
                    if x is not None:
                        rows.append((x, s(a, Pa), C)); continue
                    x = near(a, c, Pa, Pc)
                    rows.append((x, s(b, Pb), C) if x is not None else (s(a, Pa), s(b, Pb), s(c, Pc)))
    return torch.from_numpy(np.asarray(rows, dtype=np.int32))


class RingPauli3Linear(nn.Module):
    """nn.Linear over all pauli3 (order 3) or pauli2 (order 2) features; input: compact values."""

    def __init__(self, n, l, num_classes, order=3):
        super().__init__()
        self.register_buffer("index", feature_index(n, l).long()[:None if order == 3 else 3 * n + 9 * n * (n - 1) // 2])
        self.linear = nn.Linear(self.index.shape[0], num_classes)

    def forward(self, x):
        if not self.training and x.shape[0] > 256:
            return torch.cat([self(x[i:i + 256]) for i in range(0, x.shape[0], 256)])
        with torch.no_grad():
            x = torch.cat([x, torch.ones(x.shape[0], 1, device=x.device, dtype=x.dtype)], 1)
            f = x[:, self.index[:, 0]] * x[:, self.index[:, 1]] * x[:, self.index[:, 2]]
        return self.linear(f)


def accuracy(clf, feats, labels, device):
    with torch.no_grad():
        pred = torch.cat([clf(feats[i:i + 4096].to(device)).argmax(1).cpu() for i in range(0, len(feats), 4096)])
    return 100 * (pred == labels).float().mean().item()


def probe(x_fit, l_fit, x_val, l_val, x_te, l_te, make_clf, lr, epochs, device):
    set_seed(0)
    clf = make_clf().to(device)
    opt = optim.Adam(clf.parameters(), lr=lr, weight_decay=1e-6)
    loader = DataLoader(TensorDataset(x_fit, l_fit), batch_size=256, shuffle=True)
    best_val, test_at_val, best_test = -1.0, 0.0, 0.0
    for epoch in range(1, epochs + 1):
        for g in opt.param_groups:
            g["lr"] = lr * (0.1 if epoch > 60 else 1) * (0.1 if epoch > 80 else 1)
        clf.train()
        for x, y in loader:
            loss = nn.functional.cross_entropy(clf(x.to(device)), y.to(device))
            opt.zero_grad(); loss.backward(); opt.step()
        clf.eval()
        val, test = accuracy(clf, x_val, l_val, device), accuracy(clf, x_te, l_te, device)
        best_test = max(best_test, test)
        if val > best_val:
            best_val, test_at_val = val, test
    return best_val, test_at_val, best_test, val, test


def summarize(out):
    """One row per cell (order, epoch included) and learning rate, mean ± population std over seeds; * = highest mean validation, only when every learning rate of the cell has 5 seeds."""
    R = {}
    for f in glob.glob(f"{out}/*.res"):
        cell = re.sub(r"_seed\d+", "", os.path.basename(f)[:-4])
        for m in re.finditer(r"order=(\d) .*?lr=(\S+) best_val=([\d.]+) test_at_val=([\d.]+) best_test=([\d.]+)", open(f).read()):
            R.setdefault(f"{cell}_o{m[1]}", {}).setdefault(float(m[2]), []).append((float(m[3]), float(m[4]), float(m[5])))
    print("cell\tlr\tseeds\tval\ttest_at_val\tbest_test\tpicked")
    for cell in sorted(R):
        pick = max(R[cell], key=lambda k: st.mean(a[0] for a in R[cell][k])) if all(len(v) == 5 for v in R[cell].values()) else None
        for lr in sorted(R[cell], reverse=True):
            v = R[cell][lr]; f = lambda i: f"{st.mean(a[i] for a in v):.2f} ± {st.pstdev([a[i] for a in v]):.2f}"
            print(cell, f"{lr:g}", len(v), f"{st.mean(a[0] for a in v):.2f}", f(1), f(2), "*" if lr == pick else "", sep="\t")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder"); p.add_argument("--data", default="./data"); p.add_argument("--out", default="./results_o3_lr")
    p.add_argument("--lrs", type=float, nargs="+", default=[1e-3, 3e-4, 1e-4, 3e-5]); p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--o2_lrs", type=float, nargs="*", default=[1e-3], help="order-2 learning rates, none to skip order 2")
    p.add_argument("--chunk", type=int, default=0, help="images per compact() call on the GPU (zzL), default as used in the reported runs (8 at d=64, L=3)")
    p.add_argument("--summarize", metavar="DIR", help="print the table of a results directory and exit")
    a = p.parse_args()
    if a.summarize:
        return summarize(a.summarize)
    name = os.path.basename(a.encoder)[:-4]
    m = re.fullmatch(r"(.+)_(hz|zz\d+)_d(\d+)_tau[\d.]+_seed\d+(_ep\d+)?", name); assert m, name
    dataset, method, dim = m[1], m[2], int(m[3])
    os.makedirs(a.out, exist_ok=True); res = f"{a.out}/{name}.res"
    done = re.findall(r"order=(\d) .*?lr=(\S+) best_val", open(res).read()) if os.path.exists(res) else []
    todo = [(o, lr) for o, lrs in ((3, a.lrs), (2, a.o2_lrs)) for lr in lrs if not any(int(x) == o and abs(lr - float(z)) < 1e-12 for x, z in done)]
    if not todo:
        print(res, "already has every learning rate"); return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); workers = int(os.environ.get("NUM_WORKERS", 4)); t0 = time.time()
    encoder = Encoder(dim).to(device); encoder.load_state_dict(torch.load(a.encoder, map_location=device))
    y_tr, l_tr = encode(encoder, dataset, "train", device, workers, a.data); y_te, l_te = encode(encoder, dataset, "test", device, workers, a.data)
    fit, va = validation_split(l_tr); nc = len(DATASETS[dataset][1])
    print(f"{name}: fit={int(fit.sum())} val={int(va.sum())} test={len(l_te)} classes={nc} on {device} [{time.time() - t0:.0f}s]", flush=True)
    if method == "hz":
        x_tr, x_te = y_tr, y_te; make = lambda o: HZk3Linear(dim, nc, o)
    elif dim >= 6 * int(method[2:]) + 1:
        l = int(method[2:]); chunk = a.chunk or max(1, min(256, int(3e8 // (dim * 2 ** (6 * l + 1)))))
        def comp(y):
            out = []
            for i in range(0, len(y), chunk):
                out.append(compact(y[i:i + chunk].to(device), dim, l).cpu())
                if (i // chunk) % max(1, 2000 // chunk) == 0:
                    print(f"compact {i}/{len(y)} [{time.time() - t0:.0f}s]", flush=True)
            return torch.cat(out)
        x_tr, x_te = comp(y_tr), comp(y_te); make = lambda o: RingPauli3Linear(dim, l, nc, o)
    else:
        l = int(method[2:]); chunk = a.chunk or 64; n2 = 3 * dim + 9 * dim * (dim - 1) // 2; order = max(o for o, _ in todo)
        def comp(y):
            return torch.cat([dense_features(y[i:i + chunk].to(device), dim, l, order).cpu() for i in range(0, len(y), chunk)])
        x_tr, x_te = comp(y_tr), comp(y_te); print(f"dense features {x_tr.shape[1]} [{time.time() - t0:.0f}s]", flush=True)
        make = lambda o: nn.Linear(x_tr.shape[1] if o == 3 else n2, nc)
    for o, lr in todo:
        c = make(o); F = c.linear.in_features if hasattr(c, "linear") else c.in_features; keep = F if method != "hz" and dim < 6 * int(method[2:] or 0) + 1 else None
        X_tr, X_te = (x_tr[:, :keep], x_te[:, :keep]) if keep else (x_tr, x_te)
        val, tv, bt, fv, ft = probe(X_tr[fit], l_tr[fit], X_tr[va], l_tr[va], X_te, l_te, lambda: make(o), lr, a.epochs, device)
        line = f"LRRESULT {name} model={method} order={o} features={F} lr={lr:g} best_val={val:.2f} test_at_val={tv:.2f} best_test={bt:.2f} final_val={fv:.2f} final_test={ft:.2f}"
        print(f"{line} [{time.time() - t0:.0f}s]", flush=True)
        with open(res, "a") as f:
            f.write(line + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
