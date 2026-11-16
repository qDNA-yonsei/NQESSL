"""
Pair similarities for the classical-kernel encoders of t2k.py (ResNet-18 or the lightweight CNN): positive / negative similarity, alignment and uniformity, measured
with the kernel each model was TRAINED with. All kernels have k(y, y) = 1, so the feature-space (RKHS) distance is
distance^2 = |phi(y) - phi(y')|^2 = 2 (1 - s), as for the cosine / fidelity models of align_unif.py.
Everything else is as align_unif.py: two views of each of the 10,000 CIFAR-10 test images (training augmentation nf.AUG, drawn once with
torch / numpy seed 1234, runs/figures/views_test.pt), encoder in eval mode, batch 512; pos / neg_same / neg_diff pairs; alignment,
uniformity (alpha = 2, t = 2), AUROCs, means, quantiles and histograms on s and on log10 s (20,000 bins). rff and poly can be negative
(lo = -1), as cosine in align_unif.py.
Usage: python3 -u align_unif_ck.py resnet18|simplecnn c10_09_rbf_g0.05_nosig_d8_tau0.2_seed0
  reads runs/ck_resnet|ck_cnn/encoders/NAME.pth, writes runs/figures/ck_resnet|ck_cnn/out/NAME.pt
"""
import os
import re
import sys

import numpy as np
import torch
from PIL import Image
from torchvision import datasets

RUNS = os.environ.get("NQESSL_RUNS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs"))   # run root of the pipeline scripts
ENCODER = sys.argv[1]
GROUP = {"resnet18": "ck_resnet", "simplecnn": "ck_cnn"}[ENCODER]
ROOT = os.path.join(RUNS, GROUP)      # t2k.py run directory of this encoder: encoders/
os.chdir(ROOT)
import t2k  # noqa: E402

OUT = os.path.join(RUNS, "figures", GROUP)   # out/NAME.pt here; views_test.pt one level up, shared by all figure scripts
NB = 20000
LOG_LO = -16.0


def views():
    path = os.path.join(RUNS, "figures", "views_test.pt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        return torch.load(path)
    test = datasets.CIFAR10("./data", train=False)
    aug = t2k.augmentation(32)   # = nf.AUG
    torch.manual_seed(1234)
    np.random.seed(1234)
    v = [torch.stack([aug(Image.fromarray(x)) for x in test.data]) for _ in range(2)]
    out = {"views": v, "labels": torch.tensor(test.targets)}
    torch.save(out, path + ".tmp")
    os.replace(path + ".tmp", path)
    return out


def main():
    name = sys.argv[2]
    m = re.fullmatch(r"c10_09_(.+)_d(\d+)_tau([\d.]+)_seed(\d+)", name)
    method, dim, tau, seed = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
    path = os.path.join(OUT, "out", f"{name}.pt")
    if os.path.exists(path):
        return
    device = torch.device("cuda")
    data = views()
    lab = data["labels"].to(device)
    ck = f"encoders/{name}.pth"
    enc = t2k.Encoder(dim, sigmoid=not method.endswith("_nosig"), encoder=ENCODER).to(device)
    enc.load_state_dict(torch.load(ck, map_location=device))
    enc.eval()
    emb = t2k.ClassicalKernel(method.removesuffix("_nosig"), dim, seed).to(device)
    with torch.no_grad():
        outs = [torch.cat([enc(v[i:i + 512].to(device)) for i in range(0, len(v), 512)]).double() for v in data["views"]]
    sim = lambda a, b: emb.kernel(a, b).double()
    lo = 0.0 if emb.kind == "rbf" else -1.0   # rff (cosine of random features) and poly can be negative
    r1, r2 = outs
    n = len(lab)
    pos = torch.cat([sim(r1[i:i + 1000], r2[i:i + 1000]).diagonal() for i in range(0, n, 1000)])
    hist = {k: torch.zeros(NB, dtype=torch.float64, device=device) for k in ("pos", "neg_same", "neg_diff")}
    lhist = {k: torch.zeros(NB, dtype=torch.float64, device=device) for k in hist}
    zeros = {k: 0 for k in hist}
    sums = {k: 0.0 for k in hist}
    counts = {k: 0 for k in hist}
    unif_sum = 0.0

    def add(k, s):
        hist[k] += torch.histc(s, NB, lo, 1.0).double()
        if lo == 0.0:
            ls = torch.log10(s.clamp_min(1e-300))
            zeros[k] += int((ls < LOG_LO).sum())
            lhist[k] += torch.histc(ls.clamp(LOG_LO, 0.0), NB, LOG_LO, 0.0).double()
        sums[k] += float(s.sum())
        counts[k] += s.numel()

    add("pos", pos)
    with torch.no_grad():
        for i in range(0, n, 1000):
            S = sim(r1[i:i + 1000], r2)
            same = lab[i:i + 1000, None] == lab[None]
            notself = torch.ones_like(same)
            notself[torch.arange(len(S)), torch.arange(i, i + len(S))] = False
            add("neg_same", S[same & notself])
            add("neg_diff", S[~same])
            unif_sum += float(torch.exp(-4 * (1 - S[notself])).sum())

    def quant(h, q):
        c = torch.cumsum(h, 0) / h.sum()
        return lo + (1 - lo) * (int((c < q).sum()) + 0.5) / NB

    def auroc(hp, hn):   # P(X > Y) + P(X = Y) / 2, X ~ hp, Y ~ hn (same bins)
        p, q = hp / hp.sum(), hn / hn.sum()
        return float((p * (torch.cumsum(q, 0) - q)).sum() + 0.5 * (p * q).sum())

    neg = hist["neg_same"] + hist["neg_diff"]
    n_neg = counts["neg_same"] + counts["neg_diff"]
    res = {"model": name, "seed": seed, "tau": float(tau), "ckpt": ck, "n_images": n,
           "alignment": 2 * (1 - sums["pos"] / counts["pos"]), "uniformity": float(np.log(unif_sum / n_neg)),
           "auroc_pos_neg": auroc(hist["pos"], neg), "auroc_same_diff": auroc(hist["neg_same"], hist["neg_diff"]),
           **{f"mean_{k}": sums[k] / counts[k] for k in hist}, **{f"n_{k}": counts[k] for k in hist},
           **{f"{q}_{k}": quant(hist[k], {"q10": .1, "q50": .5, "q90": .9}[q]) for k in hist for q in ("q10", "q50", "q90")},
           **({f"frac_below_1e{int(LOG_LO)}_{k}": zeros[k] / counts[k] for k in hist} if lo == 0.0 else {}),
           "hist_range": (lo, 1.0), "log_hist_range": (LOG_LO, 0.0),
           "hist": {k: v.cpu() for k, v in hist.items()}, "log_hist": {k: v.cpu() for k, v in lhist.items()} if lo == 0.0 else None}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(res, path)
    print(f"{name}: align {res['alignment']:.4f} unif {res['uniformity']:.4f} auroc {res['auroc_pos_neg']:.4f} "
          f"mean pos {res['mean_pos']:.4f} same {res['mean_neg_same']:.4f} diff {res['mean_neg_diff']:.4f}", flush=True)


if __name__ == "__main__":
    main()
