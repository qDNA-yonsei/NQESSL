"""
Pair similarities of the SimCLR / HZ / ZZ encoders of Figures 4 (ResNet-18) and 6 (lightweight CNN): d = 8, CIFAR-10 0-9,
tau 0.1, seed 0, trained by simclr_train.py (no projection head), hz_classical.py and kernel_ssl.py --kernel full/full2/full3.
Each model's similarity is the one it was trained with (similarity_models.load: cosine for SimCLR, fidelity for HZ / ZZ).
Two training-augmented views of each of the 10,000 test images (results/figures/views_test.pt, seed 1234, shared with
align_unif_ck.py); positive pairs, same-class and different-class negative pairs; alignment, uniformity, AUROCs, means,
quantiles and histograms (20,000 bins) on s and on log10 s.
Usage: python3 -u align_unif.py resnet18|simplecnn simclr_noph|hz|zz1|zz2|zz3 CKPT
       -> results/figures/q_resnet/out/c10_09_<model>_r18_d8_tau0.1_seed0.pt (ResNet-18)
          results/figures/q_cnn/out/c10_09_<model>_d8_tau0.1_seed0.pt (lightweight CNN; simclr_noph is written as simclr)
"""
import os
import sys

import numpy as np
import torch

from similarity_models import load  # noqa: E402

FIGD = os.environ.get("NQESSL_FIGURES", "results/figures")   # figure outputs, relative to the repository root
VIEWS = os.path.join(FIGD, "views_test.pt")
NB = 20000
LOG_LO = -16.0


def main():
    arch, model, ck = sys.argv[1:4]
    if arch == "resnet18":
        name, root = f"c10_09_{model}_r18_d8_tau0.1_seed0", os.path.join(FIGD, "q_resnet")
    else:
        name, root = f"c10_09_{model.replace('simclr_noph', 'simclr')}_d8_tau0.1_seed0", os.path.join(FIGD, "q_cnn")
    path = os.path.join(root, "out", f"{name}.pt")
    if os.path.exists(path):
        return
    device = torch.device("cuda")
    data = torch.load(VIEWS)
    lab = data["labels"].to(device)
    enc, simf = load(model, arch, ck, device)
    with torch.no_grad():
        outs = [torch.cat([enc(v[i:i + 512].to(device)) for i in range(0, len(v), 512)]).double() for v in data["views"]]
    sim = lambda a, b: simf(a, b).double()
    lo = -1.0 if model == "simclr_noph" else 0.0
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
    res = {"model": name, "seed": 0, "tau": 0.1, "ckpt": ck, "n_images": n,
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
