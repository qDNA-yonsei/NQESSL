"""K90 for SimCLR (no projection head; cosine similarity on the encoder output u).
1 - cos(u, u') = 1/2 sum_a (z_a - z'_a)^2 with z = u / |u|, so the negative-pair separation splits over coordinates:
  raw K90 : s_a = E_neg[(z_a - z'_a)^2] in the encoder's own coordinates (the direct analogue of HZ's per-qubit K90);
  PCA K90 : the same total split over the principal axes of the negative-pair difference D = z_i - z'_j
            (eigenvalues of E_neg[D D^T]; rotation-invariant, and the smallest count over all orthonormal bases).
Same images, views and pairs as diag_sat.py's budget test (2000 test images, two training-augmented views, 20000 pairs).
Usage: python3 -u diag_k90_simclr.py --dataset cifar10 --dim 64 --ckpt X --tag T [--out_dir results/k90_simclr]
       python3 diag_k90_simclr.py --summarize results/k90_simclr"""
import argparse, glob, json, os, re, statistics as st
from collections import defaultdict

import torch
from torchvision import datasets, transforms

import diag_sat as ds


def k_at(vals, q):
    share = vals.sort(descending=True).values.cumsum(0) / vals.sum()
    return int((share < q).sum()) + 1


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["cifar10", "cifar100", "stl10"]); p.add_argument("--dim", type=int)
    p.add_argument("--ckpt"); p.add_argument("--tag"); p.add_argument("--data_dir", default="./data")
    p.add_argument("--out_dir", default="results/k90_simclr"); p.add_argument("--summarize")
    a = p.parse_args()
    if a.summarize:
        return summarize(a.summarize)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); os.makedirs(a.out_dir, exist_ok=True)
    if a.dataset == "stl10":
        test = datasets.STL10(a.data_dir, split="test", download=False)
    else:
        test = (datasets.CIFAR100 if a.dataset == "cifar100" else datasets.CIFAR10)(a.data_dir, train=False, download=True)
    aug = ds.AUG_STL if a.dataset == "stl10" else ds.AUG
    g = torch.Generator().manual_seed(0)                                  # identical sampling to diag_sat.py
    idx_c = torch.randperm(len(test), generator=g)[:5000].tolist()
    torch.manual_seed(1)
    v1 = torch.stack([aug(test[i][0]) for i in idx_c[:2000]]); v2 = torch.stack([aug(test[i][0]) for i in idx_c[:2000]])
    enc, arch = ds.load(a.ckpt, a.dim, dev)
    _, u1 = ds.run(enc, v1, dev); _, u2 = ds.run(enc, v2, dev)
    z1, z2 = torch.nn.functional.normalize(u1, dim=1), torch.nn.functional.normalize(u2, dim=1)
    i, j = torch.randint(2000, (20000,), generator=g), torch.randint(2000, (20000,), generator=g); k = i != j
    D = z1[i[k].to(dev)] - z2[j[k].to(dev)]                               # negative-pair differences
    s_raw = D.pow(2).mean(0)
    ev = torch.linalg.eigvalsh(D.T @ D / len(D)).clamp_min(0)
    Dp = z1 - z2                                                          # positive pairs (same image, two views)
    res = {"dataset": a.dataset, "dim": a.dim, "ckpt": a.ckpt, "arch": arch if arch == "resnet18" else list(arch),
           "neg_total": float(s_raw.sum()), "neg_mean_1mcos": float(s_raw.sum() / 2), "pos_mean_1mcos": float(Dp.pow(2).sum(1).mean() / 2),
           "K90_raw": k_at(s_raw, 0.9), "K50_raw": k_at(s_raw, 0.5), "K90_pca": k_at(ev, 0.9), "K50_pca": k_at(ev, 0.5),
           "pr_raw": float(s_raw.sum() ** 2 / (s_raw ** 2).sum()), "pr_pca": float(ev.sum() ** 2 / (ev ** 2).sum())}
    json.dump(res, open(os.path.join(a.out_dir, a.tag + ".json"), "w"), indent=1)
    print(a.tag, json.dumps(res), flush=True)


def summarize(d):
    g = defaultdict(list)
    for f in glob.glob(d + "/*.json"):
        m = re.match(r".*/(\w+?)_(r18|simple)_d(\d+)_t([\d.]+)_s\d\.json", f)
        g[(m[1], m[2], int(m[3]), m[4])].append(json.load(open(f)))
    f_ = lambda v: f"{st.mean(v):.1f}±{st.pstdev(v):.1f}"
    print("dataset encoder d tau n | K90 raw | K90 PCA | PR raw | PR PCA")
    for key in sorted(g, key=lambda k: (k[0], k[1], k[2])):
        R = g[key]
        print(*key, len(R), "|", f_([r["K90_raw"] for r in R]), "|", f_([r["K90_pca"] for r in R]), "|",
              f_([r["pr_raw"] for r in R]), "|", f_([r["pr_pca"] for r in R]))


if __name__ == "__main__":
    main()
