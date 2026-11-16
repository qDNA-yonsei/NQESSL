"""
align_unif_q.py (~/NQESSL_zz/analysis_align) for the ResNet-18, d = 8, CIFAR-10 0-9, tau 0.1, seed 0 encoders handed over from the
sec4.2_embedding_readout/table1_resnet_embeddings.sh-style training (directory $R18_ENCODERS_DIR: SimCLR w/o ph, HZ, ZZ depth 1-3; r18_models.load gives each encoder and the similarity
it was trained with: cosine for SimCLR, fidelity for HZ / ZZ).
Same views as the classical-kernel analysis (NQESSL_ck_resnet/analysis_align/views_test.pt: two AUG views of the 10,000 test
images, torch / numpy seed 1234; nqessl_fast.AUG is the same augmentation), same pairs, alignment, uniformity, AUROCs,
quantiles, histograms (20,000 bins) as align_unif_q.py.
Usage: python3 -u align_unif_r.py simclr_noph | hz | zz1 | zz2 | zz3 -> out/c10_09_<model>_r18_d8_tau0.1_seed0.pt
       python3 -u align_unif_r.py hz_d<D> (D = 8 ... 512: HZ dimension study, $R18_HZ_DIMS_DIR, load_hz.py (not included))
                                         -> out/c10_09_hz_r18_d<D>_tau0.1_seed0.pt (d = 8 is the same checkpoint as hz)
"""
import os
import sys

import numpy as np
import torch

RUNS = os.environ.get("NQESSL_RUNS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs"))   # run root of the pipeline scripts
ROOT = os.path.join(RUNS, "figures", "q_resnet")   # out/NAME.pt (was /mnt/data1/.../NQESSL_resnet_q)
# HAND: folder with ckpt/{simclr_noph,hz,zz1,zz2,zz3}_t0.1_s0.pth, the ResNet-18 d = 8 CIFAR-10 tau 0.1 seed 0 encoders (trained on the
# simclr_train.py / hz_classical.py / kernel_ssl.py). HZD: HZ encoders of a d sweep (hz_d<d> models), not used in the paper figures.
HAND = os.environ.get("R18_ENCODERS_DIR", os.path.join(RUNS, "r18_encoders"))
HZD = os.environ.get("R18_HZ_DIMS_DIR", os.path.join(RUNS, "r18_hz_dims"))
from r18_models import load  # noqa: E402   loaders of the main-package ResNet-18 encoders

VIEWS = os.path.join(RUNS, "figures", "views_test.pt")
NB = 20000
LOG_LO = -16.0


def main():
    model = sys.argv[1]
    hzd = model.startswith("hz_d")
    name = f"c10_09_hz_r18_d{model[4:]}_tau0.1_seed0" if hzd else f"c10_09_{model}_r18_d8_tau0.1_seed0"
    path = os.path.join(ROOT, "out", f"{name}.pt")
    if os.path.exists(path):
        return
    device = torch.device("cuda")
    data = torch.load(VIEWS)
    lab = data["labels"].to(device)
    if hzd:
        sys.path.insert(0, HZD)
        from load_hz import fidelity, load_hz
        ck = os.path.join(HZD, "ckpt", f"hz_d{model[4:]}_t0.1_s0.pth")
        enc = load_hz(int(model[4:]), ck, device)
        # closed-form product-state fidelity, chunked (the broadcast is rows x cols x d doubles)
        simf = lambda a, b: torch.cat([fidelity(a[i:i + 32], b) for i in range(0, len(a), 32)])
    else:
        ck = os.path.join(HAND, "ckpt", f"{model}_t0.1_s0.pth")
        enc, simf = load(model, ck, device)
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
    if hzd:   # no source-server reference histograms for the dimension study
        print(f"{name}: align {res['alignment']:.4f} unif {res['uniformity']:.4f} mean pos {res['mean_pos']:.4f} "
              f"same {res['mean_neg_same']:.4f} diff {res['mean_neg_diff']:.4f} auroc {res['auroc_pos_neg']:.4f}", flush=True)
        return
    ref = torch.load(os.path.join(HAND, "hist_ref", {"simclr_noph": "simclr_noph", "hz": "nqessl_hz", "zz1": "nqessl_full",
                                                     "zz2": "nqessl_full2", "zz3": "nqessl_full3"}[model] + "_t0.1_s0.pt"))
    print(f"{name}: align {res['alignment']:.4f} (source {ref['alignment']:.4f}) unif {res['uniformity']:.4f} "
          f"(source {ref['uniformity']:.4f}) mean pos {res['mean_pos']:.4f} ({ref['mean_pos']:.4f}) same {res['mean_neg_same']:.4f} "
          f"({ref['mean_neg_same']:.4f}) diff {res['mean_neg_diff']:.4f} ({ref['mean_neg_diff']:.4f})", flush=True)


if __name__ == "__main__":
    main()
