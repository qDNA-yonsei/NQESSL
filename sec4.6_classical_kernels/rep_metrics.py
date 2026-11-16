"""
Representation-analysis metrics (reviewer request) for one pretrained encoder and one or more readouts.

Representations ("readouts", the features a linear classifier would see):
  raw            encoder output (d numbers; pi*sigmoid unless --no_sigmoid)
  pauli:K        1..K-qubit Pauli expectations of the ring ZZ embedding state (--kernel full / full2 / full3: 8-qubit state
                 vector; ringL: ring ZZ of depth L on d qubits by the light cone, K = 2)
  prod:K         non-zero 1..K-qubit Pauli expectations of the HZ product state (products of cos y, -sin y)

Metrics, computed on the test images of --classes (default CIFAR-10 classes 0-4: 5,000 images; 0-9: CIFAR-10, 10,000;
0-99: CIFAR-100, 10,000; stl10: STL-10, 8,000) unless noted:
  eff_rank          exp(entropy of the normalised covariance eigenvalues)            [Roy & Vetterli; Eq. (8) of the paper]
  part_ratio        participation ratio (sum lambda)^2 / sum lambda^2
  twonn_id          TwoNN intrinsic-dimension estimate (Facco et al. 2017), Euclidean distances
  top1_var          variance fraction of the first principal component
  n90, n99          number of principal components for 90% / 99% of the variance
  spec_alpha        power-law decay exponent of the eigenvalue spectrum (lambda_i ~ i^-alpha, fitted on i = 1..min(50, rank))
  cos_intra/inter   mean cosine similarity of mean-centred features within / between classes
  fisher            trace(S_between) / trace(S_within)
  silhouette        mean silhouette coefficient (Euclidean), class labels as clusters
  knn_acc, ncm_acc  20-nearest-neighbour (cosine, training set as reference) and nearest-class-mean test accuracy (%)
  align, uniform    alignment E||z - z+||^2 over two augmented views of each test image and uniformity
                    log E exp(-2||z - z'||^2), on mean-centred (training-set mean), L2-normalised features
                    (Wang & Isola 2020); lower is better for both

Usage: python3 -u rep_metrics.py --ckpt CKPT --dim 8 --encoder simplecnn --classes 0-9 --kernel full3 --readouts pauli:2 --out results.json
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import nqessl_fast as nf
import hz_classical as nc
import kernel_ssl as ks
from hz_eval_k import product_features


class AnyEncoder(nc.Encoder):
    """ResNet-18 / simple-CNN backbone + d-dim output layer; pi*sigmoid output unless use_sigmoid is False."""

    def __init__(self, dim, arch, use_sigmoid):
        super().__init__(dim, arch)
        self.use_sigmoid = use_sigmoid

    def forward(self, x):
        y = self.fc(self.features(x).flatten(1))
        return torch.sigmoid(y) * np.pi if self.use_sigmoid else y


def make_emb(args):
    """ZZ embedding for pauli:K; ringL = ring ZZ depth L on d qubits without the state vector (zz_ring.py, d >= 4L + 1, K = 2 only)."""
    if args.kernel.startswith("ring"):
        import zz_ring
        return zz_ring.ZZRing(args.dim, int(args.kernel[4:]))
    return ks.ZZDepth(int(args.kernel[-1])) if args.kernel in ("full2", "full3") else nf.Embedding(args.kernel)


def make_readout(spec, args, state):
    kind, *rest = spec.split(":")
    if kind == "raw":
        return lambda y: y.double()
    if kind == "pauli":
        emb = make_emb(args)
        k = int(rest[0])
        return lambda y: torch.cat([emb.pauli_features(y[i:i + 1024].double(), k) for i in range(0, len(y), 1024)]).double()
    if kind == "prod":
        k = int(rest[0])
        return lambda y: torch.cat([product_features(y[i:i + 512], k) for i in range(0, len(y), 512)]).double()
    raise ValueError(spec)


@torch.no_grad()
def encode(encoder, dataset, device, workers, batch=512):
    encoder.eval()
    ys, labels = [], []
    for img, label in DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=workers):
        ys.append(encoder(img.to(device)).cpu()); labels.append(label)
    return torch.cat(ys), torch.cat(labels)


def spectrum_metrics(F):
    X = F - F.mean(0)
    lam = torch.linalg.svdvals(X).pow(2) / (len(X) - 1)
    lam = lam[lam > lam[0] * 1e-12]
    p = lam / lam.sum()
    cum = torch.cumsum(p, 0)
    m = min(50, len(lam))
    idx = torch.arange(1, m + 1, dtype=torch.float64)
    A = torch.stack([torch.log(idx), torch.ones(m, dtype=torch.float64)], 1)
    slope = torch.linalg.lstsq(A, torch.log(lam[:m]).unsqueeze(1)).solution[0].item()
    return {"eff_rank": torch.exp(-(p * torch.log(p)).sum()).item(), "part_ratio": (lam.sum() ** 2 / (lam ** 2).sum()).item(),
            "top1_var": p[0].item(), "n90": int((cum < 0.90).sum().item()) + 1, "n99": int((cum < 0.99).sum().item()) + 1,
            "spec_alpha": -slope}


def twonn(F):
    d = torch.cdist(F, F)
    d.fill_diagonal_(float("inf"))
    r = torch.topk(d, 2, dim=1, largest=False).values
    ok = r[:, 0] > 0
    mu = r[ok, 1] / r[ok, 0]
    return (ok.sum() / torch.log(mu).sum()).item()


def class_metrics(F, y, F_ref, y_ref):
    classes = y.unique()
    mean = F.mean(0)
    X = F - mean
    Xn = torch.nn.functional.normalize(X, dim=1)
    S = Xn @ Xn.T
    same = y[:, None] == y[None, :]
    off = ~torch.eye(len(y), dtype=torch.bool)
    out = {"cos_intra": S[same & off].mean().item(), "cos_inter": S[~same].mean().item()}
    mus = torch.stack([F[y == c].mean(0) for c in classes])
    sw = sum(((F[y == c] - mus[i]) ** 2).sum() for i, c in enumerate(classes))
    sb = sum((y == c).sum() * ((mus[i] - mean) ** 2).sum() for i, c in enumerate(classes))
    out["fisher"] = (sb / sw).item()
    D = torch.cdist(F, F)
    per_class = torch.stack([D[:, y == c].sum(1) / ((y == c).sum() - (y == c).double()) for c in classes], 1)   # mean distance to each class
    own = (y[:, None] == classes[None, :])
    a = per_class[own]
    b = per_class.masked_fill(own, float("inf")).min(1).values
    out["silhouette"] = ((b - a) / torch.maximum(a, b)).mean().item()
    out["ncm_acc"] = 100 * (classes[torch.cdist(F, mus).argmin(1)] == y).double().mean().item()
    # 20-NN with cosine similarity, training set as reference
    Rn = torch.nn.functional.normalize(F_ref - F_ref.mean(0), dim=1)
    Qn = torch.nn.functional.normalize(F - F_ref.mean(0), dim=1)
    pred = []
    for i in range(0, len(Qn), 1000):
        nn_idx = (Qn[i:i + 1000] @ Rn.T).topk(20, dim=1).indices
        votes = torch.nn.functional.one_hot(y_ref[nn_idx], int(classes.max()) + 1).sum(1)
        pred.append(votes.argmax(1))
    out["knn_acc"] = 100 * (torch.cat(pred) == y).double().mean().item()
    return out


def align_uniform(Z1, Z2, mean):
    z1, z2 = torch.nn.functional.normalize(Z1 - mean, dim=1), torch.nn.functional.normalize(Z2 - mean, dim=1)
    align = (z1 - z2).pow(2).sum(1).mean().item()
    d2 = torch.pdist(z1).pow(2)
    return {"align": align, "uniform": torch.log(torch.exp(-2 * d2).mean()).item()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--dim", type=int, default=8)
    p.add_argument("--no_sigmoid", action="store_true")
    p.add_argument("--encoder", choices=["resnet18", "simplecnn"], default="resnet18")
    p.add_argument("--kernel", default="full", help="ZZ embedding for pauli:K readouts (full, full2, full3: 8 qubits; ringL = ring ZZ depth L on --dim qubits, zz_ring.py)")
    p.add_argument("--readouts", nargs="+", required=True)
    p.add_argument("--classes", choices=["0-4", "0-9", "0-99", "stl10"], default="0-4",
                   help="0-9: all of CIFAR-10, 0-99: CIFAR-100, stl10: STL-10 (labelled train 5,000 / test 8,000, 96 x 96)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = int(os.environ.get("NUM_WORKERS", len(os.sched_getaffinity(0))))

    state = torch.load(args.ckpt, map_location="cpu")
    encoder = AnyEncoder(args.dim, args.encoder, not args.no_sigmoid)
    missing, unexpected = encoder.load_state_dict(state, strict=False)
    assert not missing and all(k.startswith(("rff.", "projection_head")) for k in unexpected), (missing, unexpected)
    encoder.to(device)

    plain = transforms.ToTensor()
    y_tr, l_tr = encode(encoder, nf.class_subset(nf.cifar(args.classes, True, plain), args.classes), device, workers)
    y_te, l_te = encode(encoder, nf.class_subset(nf.cifar(args.classes, False, plain), args.classes), device, workers)
    views = []
    for seed in (0, 1):      # two augmented views of every test image (training augmentation)
        nf.set_seed(100 + seed)
        aug = nf.AUG_STL if args.classes == "stl10" else nf.AUG
        views.append(encode(encoder, nf.class_subset(nf.cifar(args.classes, False, aug), args.classes), device, 0)[0])

    results = {}
    for spec in args.readouts:
        f = make_readout(spec, args, state)
        with torch.no_grad():
            F_te, F_tr, V1, V2 = f(y_te), f(y_tr), f(views[0]), f(views[1])
        keep = F_tr.abs().amax(0) > 1e-9          # drop identically-zero features (Pauli readouts)
        F_te, F_tr, V1, V2 = F_te[:, keep], F_tr[:, keep], V1[:, keep], V2[:, keep]
        m = {"features": int(keep.sum())}
        m.update(spectrum_metrics(F_te)); m["twonn_id"] = twonn(F_te)
        m.update(class_metrics(F_te, l_te, F_tr, l_tr)); m.update(align_uniform(V1, V2, F_tr.mean(0)))
        results[spec] = m
        print(spec, json.dumps({k: round(v, 4) for k, v in m.items()}), flush=True)
    json.dump(results, open(args.out, "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
