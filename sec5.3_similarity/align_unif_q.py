"""
align_unif.py (NQESSL_conv) for the simple-CNN d = 8 CIFAR-10 0-9 models: HZ / ZZ depth 1-3 (fidelity, t2z.py, ~/NQESSL_zz) and SimCLR with
projection head (cosine, t2b.py, NQESSL_brl). Similarity is the one each model was trained with; for simclr_ph it is the cosine of the d-dim
representation (before the head, what the linear probe sees), or of the 128-dim head output with the suffix _head. simclr: SimCLR without
head (cosine of the raw d-dim output, t2s.py, ~/NQESSL_simple).
Same views as the classical-kernel analysis (NQESSL_ck_resnet/analysis_align/views_test.pt: two nf.AUG views of the 10,000 test images,
torch / numpy seed 1234; t2z / t2b / t2k augmentations are identical), same pairs, alignment, uniformity, AUROCs, quantiles, histograms.
Usage: python3 -u align_unif_q.py c10_09_zz1_d8_tau0.02_seed0 | c10_09_simclr_ph_d8_tau0.5_seed0[_head] -> out/NAME.pt
"""
import os
import re
import sys

import numpy as np
import torch

RUNS = os.environ.get("NQESSL_RUNS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs"))   # run root of the pipeline scripts
ZZ = os.path.join(RUNS, "cnn")              # t2s.py / t2z.py encoders (was ~/NQESSL_zz and ~/NQESSL_simple)
try:
    import t2b  # noqa: E402   simclr_ph only (NQESSL_brl, not part of the paper figures, not included)
except ImportError:
    t2b = None
import t2s  # noqa: E402
import t2z  # noqa: E402

OUT = os.path.join(RUNS, "figures", "q_cnn")   # out/NAME.pt
VIEWS = os.path.join(RUNS, "figures", "views_test.pt")   # written by align_unif_ck.py
BRL = os.environ.get("SIMCLR_PH_DIR", "")   # NQESSL_brl (simclr_ph encoders), not included
NB = 20000
LOG_LO = -16.0


def main():
    name = sys.argv[1]
    m = re.fullmatch(r"c10_09_(.+)_d(\d+)_tau([\d.]+)_seed(\d+)(_head)?", name)
    method, dim, tau, seed, head = m.group(1), int(m.group(2)), m.group(3), int(m.group(4)), bool(m.group(5))
    path = os.path.join(OUT, "out", f"{name}.pt")
    if os.path.exists(path):
        return
    device = torch.device("cuda")
    data = torch.load(VIEWS)
    lab = data["labels"].to(device)
    ck = name.removesuffix("_head") + ".pth"
    if method == "simclr_ph":
        ck = f"{BRL}/encoders/{ck}"
        enc = t2b.Encoder(dim, sigmoid=False, head=True).to(device)
        emb = None
    elif method == "simclr":
        ck = f"{ZZ}/encoders/{ck}"
        enc = t2z.Encoder(dim, sigmoid=False).to(device)   # = t2s.Encoder
        emb = None
    else:
        ck = f"{ZZ}/encoders/{ck}" if method.startswith("zz") else f"{ZZ}/encoders/{ck}"
        enc = t2z.Encoder(dim, sigmoid=True).to(device)
        emb = (t2s.HZEmbedding(dim) if method == "hz" else t2z.ZZEmbedding(dim, int(method[2:]))).to(device)
    enc.load_state_dict(torch.load(ck, map_location=device))
    enc.eval()
    f = enc.project if head else enc
    with torch.no_grad():
        outs = [torch.cat([f(v[i:i + 512].to(device)) for i in range(0, len(v), 512)]).double() for v in data["views"]]
    if emb is None:
        outs = [torch.nn.functional.normalize(o, dim=1) for o in outs]
        sim = lambda a, b: a @ b.T
        lo = -1.0
    else:
        sim = lambda a, b: emb.fidelity(a, b).double()
        lo = 0.0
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
