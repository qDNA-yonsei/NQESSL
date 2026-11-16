"""
How much fidelity geometry is retained by the k-order Pauli readout (k = 1..4) of pretrained NQESSL encoders.

No training. For each configuration and seed the frozen encoder (eval mode) maps a fixed subset of the existing
validation split to angles y = pi * sigmoid(.), the existing embedding code prepares exact 8-qubit statevectors
|psi_i>, and every readout order k = 1, 2, 3, 4 is taken from those same states.

Metric (ratio of sums, not a mean of ratios):
    R_k = [2^-n sum_{i<j} ||phi_i^(<=k) - phi_j^(<=k)||^2] / [sum_{i<j} 2 (1 - F_ij)]
        = V_phi_k / (2^n V_rho),
    V_phi_k = sum_i ||phi_i^(<=k) - mean phi^(<=k)||^2        (raw Pauli expectations, all strings of weight 1..k)
    V_rho   = sum_i ||rho_i - mean rho||_HS^2 = m - ||S||_HS^2 / m,   S = sum_i |psi_i><psi_i|   (pure states)
R_k is the fraction of the aggregate squared Hilbert-Schmidt distance (= 2(1 - fidelity)) retained by the
order-<=k coordinates. 0 <= R_1 <= ... <= R_4 <= 1 must hold; violations are reported, never clipped.

Configurations (the 8-dim ResNet-18 embedding/readout ablation, CIFAR-10 classes 0-4, pretraining epoch 100):
    HZ   depth 1 : ckpt400/nqessl_hz/seed{s}/ep100.pth     (tau 0.2)  embedding nqessl_fast.Embedding("HZ")
    fullZZ depth 1 : ckpt400/nqessl_full/seed{s}/ep100.pth     (tau 0.2)  embedding nqessl_fast.Embedding("full")
    fullZZ depth 2 : ckpt_r8zz/fullZZ2_t0.2/seed{s}/ep100.pth  (tau 0.2)  embedding kernel_ssl.ZZDepth(2)
    fullZZ depth 3 : ckpt_r8zz/fullZZ3_t0.1/seed{s}/ep100.pth  (tau 0.1)  embedding kernel_ssl.ZZDepth(3)
The temperatures are the validation-selected ones of the ablation table; --ckpt NAME=PATTERN overrides a pattern.

Usage: python3 -u analyze_pauli_retention.py [--n_images 1024] [--subset_seed 0] [--out results/pauli_retention]
       python3 -u analyze_pauli_retention.py --checks_only
"""
import argparse
import csv
import json
import math
import os
import re
import statistics as st
from itertools import combinations

import numpy as np
import torch
from torchvision import transforms

import nqessl_fast as nf
import hz_classical as nc
import kernel_ssl as ks
from dim_eval_val import stratified_split, VAL_FRACTION, SPLIT_SEED

CONFIGS = [  # name, label, checkpoint pattern, embedding factory, tau, eval-log pattern for attaching accuracy
    ("HZ_d1", "HZ (depth 1)", "ckpt400/nqessl_hz/seed{s}/ep100.pth", lambda: nf.Embedding("HZ"), 0.2, None),
    ("fullZZ_d1", "fullZZ, depth 1", "ckpt400/nqessl_full/seed{s}/ep100.pth", lambda: nf.Embedding("full"), 0.2,
     "logs/eval_r8zz/fullZZ_t0.2/seed{s}_ep100.log"),
    ("fullZZ_d2", "fullZZ, depth 2", "ckpt_r8zz/fullZZ2_t0.2/seed{s}/ep100.pth", lambda: ks.ZZDepth(2), 0.2,
     "logs/eval_r8zz/fullZZ2_t0.2/seed{s}_ep100.log"),
    ("fullZZ_d3", "fullZZ, depth 3", "ckpt_r8zz/fullZZ3_t0.1/seed{s}/ep100.pth", lambda: ks.ZZDepth(3), 0.1,
     "logs/eval_r8zz/fullZZ3_t0.1/seed{s}_ep100.log"),
]
SEEDS = [0, 1, 2, 3, 4]
ENC_NAME = "ResNet-18"
KMAX = 4                                     # strings of weight 1..4: 24 + 252 + 1512 + 5670 = 7458
ORDERS = tuple(range(1, KMAX + 1))
PAULI = torch.tensor([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=torch.complex128)   # X, Y, Z


# ------------------------------------------------------------------ Pauli expectations from statevectors
def pauli_index(n, kmax):
    """Deterministic list of (qubits, letters) for every string of weight 1..kmax: by weight, then qubit subset in
    lexicographic order, then letters in X < Y < Z order with the lowest qubit varying slowest (same order as
    nqessl_fast.Embedding.pauli_features)."""
    out = []
    for m in range(1, kmax + 1):
        for qs in combinations(range(n), m):
            for code in range(3 ** m):
                letters = tuple((code // 3 ** (m - 1 - t)) % 3 for t in range(m))
                out.append((qs, letters))
    return out


def pauli_features(psi, n, kmax):
    """<psi|P|psi> (float64) for every string of weight 1..kmax, columns in pauli_index order. psi: (B, 2^n)
    complex128 with qubit 0 = most significant bit (PennyLane convention, as in nqessl_fast). Computed from the
    reduced density matrix of each qubit subset; no 2^n x 2^n Pauli matrix is formed."""
    psi = psi.to(torch.complex128).reshape(-1, *([2] * n))
    feats = []
    for m in range(1, kmax + 1):
        P = PAULI
        for _ in range(m - 1):
            P = torch.einsum("pij,qkl->pqikjl", P, PAULI).reshape(P.shape[0] * 3, P.shape[1] * 2, P.shape[2] * 2)
        for qs in combinations(range(n), m):
            t = psi.movedim(tuple(q + 1 for q in qs), tuple(range(1, m + 1))).reshape(psi.shape[0], 2 ** m, -1)
            rho = t @ t.conj().transpose(1, 2)
            feats.append(torch.einsum("bij,pji->bp", rho, P).real)
    return torch.cat(feats, 1).double()


def weights_of(n, kmax):
    return np.array([len(qs) for qs, _ in pauli_index(n, kmax)])


# ------------------------------------------------------------------ the metric
def retention(psi, F, n, kmax, zero_tol=1e-10):
    """psi: (m, 2^n) states, F: (m, #strings) their Pauli features. Returns dict with V_rho, V_phi_k, R_k."""
    m = psi.shape[0]
    S = torch.zeros(2 ** n, 2 ** n, dtype=torch.complex128)
    for i in range(0, m, 256):
        b = psi[i:i + 256].to(torch.complex128)
        S += b.T @ b.conj()                                      # S[a, c] = sum_i psi_i[a] conj(psi_i[c])
    V_rho = float(m - (S.abs() ** 2).sum().item() / m)
    w = weights_of(n, kmax)
    Fc = F - F.mean(0, keepdim=True)
    out = {"m": m, "V_rho": V_rho}
    for k in range(1, kmax + 1):
        V_phi = float((Fc[:, w <= k] ** 2).sum().item())
        out[f"V_phi_{k}"] = V_phi
        out[f"R_{k}"] = float("nan") if V_rho <= zero_tol * m else V_phi / (2 ** n * V_rho)
    out["note"] = "zero state variation: R_k undefined" if V_rho <= zero_tol * m else ""
    return out


def retention_pairwise(psi, F, n, kmax):
    """Direct pairwise definition (for the check): sums over i < j."""
    G = (psi.conj() @ psi.T).abs() ** 2
    iu = torch.triu_indices(psi.shape[0], psi.shape[0], 1)
    den = (2 * (1 - G[iu[0], iu[1]])).sum().item()
    w = weights_of(n, kmax)
    out = {}
    for k in range(1, kmax + 1):
        X = F[:, w <= k]
        D = torch.cdist(X, X) ** 2
        out[f"R_{k}"] = D[iu[0], iu[1]].sum().item() / 2 ** n / den
    return out


def random_states(m, n, gen):
    z = torch.randn(m, 2 ** n, generator=gen, dtype=torch.float64) + 1j * torch.randn(m, 2 ** n, generator=gen, dtype=torch.float64)
    return z / z.norm(dim=1, keepdim=True)


# ------------------------------------------------------------------ correctness checks
def run_checks():
    gen = torch.Generator().manual_seed(1234)
    res = {}
    # A. full-order reconstruction and the fidelity identity, n = 2 and 3
    for n in (2, 3):
        psi = random_states(40, n, gen)
        F = pauli_features(psi, n, n)
        r = retention(psi, F, n, n)
        G = (psi.conj() @ psi.T).abs() ** 2
        Gp = (1 + F @ F.T) / 2 ** n
        res[f"A_n{n}_R_n_minus_1"] = abs(r[f"R_{n}"] - 1)
        res[f"A_n{n}_fidelity_identity_maxerr"] = (G - Gp).abs().max().item()
        assert res[f"A_n{n}_R_n_minus_1"] < 1e-8 and res[f"A_n{n}_fidelity_identity_maxerr"] < 1e-8, res
    # B. centered-variance implementation = pairwise definition, n = 3 and n = 8 (k <= 3)
    for n, kmax in ((3, 2), (8, KMAX)):
        psi = random_states(60, n, gen)
        F = pauli_features(psi, n, kmax)
        a, b = retention(psi, F, n, kmax), retention_pairwise(psi, F, n, kmax)
        res[f"B_n{n}_maxdiff"] = max(abs(a[f"R_{k}"] - b[f"R_{k}"]) for k in range(1, kmax + 1))
        assert res[f"B_n{n}_maxdiff"] < 1e-8, res
    # C. HZ product states: analytic kernel and zero Z-containing strings, with the actual circuit code
    emb = nf.Embedding("HZ")
    y = torch.rand(50, 8, generator=gen, dtype=torch.float64) * math.pi
    psi = emb.states(y)
    G = (psi.conj() @ psi.T).abs() ** 2
    Ga = torch.prod(torch.cos((y.unsqueeze(1) - y.unsqueeze(0)) / 2) ** 2, dim=2)
    res["C_HZ_kernel_maxerr"] = (G - Ga).abs().max().item()
    F = pauli_features(psi, 8, KMAX)
    hasZ = np.array([2 in letters for _, letters in pauli_index(8, KMAX)])
    res["C_HZ_maxabs_strings_with_Z"] = F[:, hasZ].abs().max().item()
    res["C_HZ_nonzero_counts"] = [int(((F[:, weights_of(8, KMAX) <= k].abs().amax(0)) > 1e-9).sum()) for k in ORDERS]
    assert res["C_HZ_kernel_maxerr"] < 1e-8 and res["C_HZ_maxabs_strings_with_Z"] < 1e-8, res
    assert res["C_HZ_nonzero_counts"] == [16, 128, 576, 1696], res     # 2 * C(8,k) * 2^k ... summed over weights
    # endianness / ordering: agree with the existing implementation used in training-time evaluation
    for name, e in (("HZ", nf.Embedding("HZ")), ("full", nf.Embedding("full")), ("depth2", ks.ZZDepth(2))):
        ref = torch.cat([e.pauli_features(y[i:i + 25], KMAX) for i in (0, 25)]).double()
        res[f"order_vs_existing_{name}_maxerr"] = (pauli_features(e.states(y), 8, KMAX) - ref).abs().max().item()
        assert res[f"order_vs_existing_{name}_maxerr"] < 1e-5, res     # existing code returns float32
    # D. degenerate input
    psi = random_states(1, 3, gen).repeat(20, 1)
    r = retention(psi, pauli_features(psi, 3, 3), 3, 3)
    res["D_identical_states_R"] = [r[f"R_{k}"] for k in (1, 2, 3)]
    res["D_note"] = r["note"]
    assert all(math.isnan(v) for v in res["D_identical_states_R"]) and r["note"], res
    return res


# ------------------------------------------------------------------ data, accuracies
def validation_subset(n_images, subset_seed):
    ds = nf.class_subset(nf.cifar("0-4", True, transforms.ToTensor()), "0-4")
    labels = torch.tensor([ds.dataset.targets[i] for i in ds.indices])
    _, va = stratified_split(labels, VAL_FRACTION, SPLIT_SEED)          # the existing validation split (2,500)
    g = torch.Generator().manual_seed(subset_seed)
    pick = va[torch.randperm(len(va), generator=g)[:min(n_images, len(va))]].sort().values
    sub = torch.utils.data.Subset(ds, pick.tolist())
    return sub, pick.tolist(), [ds.indices[i] for i in pick.tolist()], len(va)


def attach_k4(pattern, seed, ckpt, out):
    """Add the k = 4 readout (pauli4_nz, logs ..._ep100_k4.log) of the same checkpoint to out."""
    p = pattern.format(s=seed).replace("_ep100.log", "_ep100_k4.log")
    if os.path.exists(p) and ckpt in open(p).read():
        r = re.search(r"readout=pauli4_nz features=(\d+) val_acc=[\d.]+ best_test_split=([\d.]+)", open(p).read())
        if r: out[4] = (int(r[1]), float(r[2]))
    return out


def attach_accuracy(pattern, seed, ckpt):
    """Best test accuracy (current protocol, best_test_split) of the matching checkpoint, or None."""
    if pattern is None:                                  # HZ readouts were evaluated by eval_valsplit.py
        p = f"logs/eval_valsplit/resnet8_HZ_t0.2/seed{seed}.log"
        if not os.path.exists(p) or ckpt not in open(p).read(): return None
        t = open(p).read(); out = {}
        for ro, k in (("k1_nz", 1), ("k2_nz", 2), ("k3_nz", 3)):
            r = re.search(rf"SPLITRESULT readout={ro} features=(\d+) best_test=([\d.]+)", t)
            if r: out[k] = (int(r[1]), float(r[2]))
        attach_k4("logs/eval_r8zz/HZ_t0.2/seed{s}_ep100.log", seed, ckpt, out)
        return out or None
    p = pattern.format(s=seed)
    if not os.path.exists(p) or ckpt not in open(p).read(): return None
    t = open(p).read(); out = {}
    for k in ORDERS:
        r = re.search(rf"readout=pauli{k}_nz features=(\d+) val_acc=[\d.]+ best_test_split=([\d.]+)", t)
        if r: out[k] = (int(r[1]), float(r[2]))
    attach_k4(pattern, seed, ckpt, out)
    return out or None


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_images", type=int, default=1024)
    ap.add_argument("--subset_seed", type=int, default=0)
    ap.add_argument("--out", default="results/pauli_retention")
    ap.add_argument("--ckpt", action="append", default=[], help="NAME=PATTERN with {s} for the seed, overrides CONFIGS")
    ap.add_argument("--checks_only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    checks = run_checks()
    print("checks passed:", json.dumps(checks), flush=True)
    if args.checks_only: return

    overrides = dict(c.split("=", 1) for c in args.ckpt)
    sub, idx_split, idx_cifar, n_val = validation_subset(args.n_images, args.subset_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = int(os.environ.get("NUM_WORKERS", 2))
    w = weights_of(8, KMAX)
    cand = {k: int((w <= k).sum()) for k in ORDERS}
    rows, missing, problems = [], [], []
    for name, label, pattern, make_emb, tau, acc_pattern in CONFIGS:
        pattern = overrides.get(name, pattern)
        emb = make_emb()
        for s in SEEDS:
            ck = pattern.format(s=s)
            if not os.path.exists(ck):
                missing.append(ck); print(f"MISSING {name} seed {s}: {ck}", flush=True); continue
            enc = nc.Encoder(8, "resnet18").to(device)
            enc.load_state_dict(torch.load(ck, map_location=device))
            y, _ = nf.encoder_outputs(enc, sub, device, workers)            # eval mode, pi * sigmoid angles
            psi = emb.states(y.double().cpu())                               # exact statevectors, complex128
            norm_err = (psi.norm(dim=1) - 1).abs().max().item()
            F = pauli_features(psi, 8, KMAX)                                 # all orders from the same states
            r = retention(psi, F, 8, KMAX)
            nz = {k: int((F[:, w <= k].abs().amax(0) > 1e-6).sum()) for k in ORDERS}
            acc = attach_accuracy(acc_pattern, s, ck)
            R = [r[f"R_{k}"] for k in ORDERS]
            tol = 1e-9
            if not any(math.isnan(v) for v in R):
                if not (R[0] >= -tol and all(a <= b + tol for a, b in zip(R, R[1:])) and R[-1] <= 1 + tol):
                    problems.append(f"{name} seed {s}: R = {R} violates 0 <= R1 <= ... <= R{KMAX} <= 1")
            row = {"config": name, "label": label, "seed": s, "checkpoint": ck, "pretrain_epoch": 100, "tau": tau,
                   "n_images": r["m"], "state_norm_maxerr": norm_err, "V_rho": r["V_rho"], "note": r["note"]}
            for k in ORDERS:
                row[f"R_{k}"] = r[f"R_{k}"]; row[f"1-R_{k}"] = 1 - r[f"R_{k}"]; row[f"V_phi_{k}"] = r[f"V_phi_{k}"]
                row[f"candidates_le{k}"] = cand[k]; row[f"nonzero_le{k}"] = nz[k]
                row[f"downstream_features_le{k}"] = acc[k][0] if acc and k in acc else ""
                row[f"lin_acc_le{k}"] = acc[k][1] if acc and k in acc else ""
            for k in ORDERS[1:]: row[f"R_{k}-R_{k-1}"] = row[f"R_{k}"] - row[f"R_{k-1}"]
            rows.append(row)
            print(f"{name} seed {s}: R = {', '.join(f'{v:.4f}' for v in R)}  nonzero {nz}  acc {acc}", flush=True)

    keys = list(rows[0].keys()) if rows else []
    with open(f"{args.out}/per_seed.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, keys); wr.writeheader(); wr.writerows(rows)
    agg = []
    for name, label, *_ in CONFIGS:
        rs = [r for r in rows if r["config"] == name]
        if not rs: continue
        a = {"config": name, "label": label, "n_seeds": len(rs), "seeds": " ".join(str(r["seed"]) for r in rs)}
        for key in [f"R_{k}" for k in ORDERS] + [f"R_{k}-R_{k-1}" for k in ORDERS[1:]] + [f"lin_acc_le{k}" for k in ORDERS]:
            v = [r[key] for r in rs if r[key] != "" and not (isinstance(r[key], float) and math.isnan(r[key]))]
            a[f"{key}_mean"] = st.mean(v) if v else ""; a[f"{key}_pstd"] = st.pstdev(v) if len(v) > 1 else (0.0 if v else "")
            a[f"{key}_n"] = len(v)
        for k in ORDERS: a[f"nonzero_le{k}"] = rs[0][f"nonzero_le{k}"]
        agg.append(a)
    with open(f"{args.out}/summary.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, list(agg[0].keys())); wr.writeheader(); wr.writerows(agg)
    json.dump({"n_images": len(idx_split), "subset_seed": args.subset_seed, "validation_split": f"stratified {VAL_FRACTION} of "
               f"CIFAR-10 classes 0-4 train, split seed {SPLIT_SEED} ({n_val} images)", "indices_in_0-4_train_subset": idx_split,
               "indices_in_cifar10_train": idx_cifar, "configs": [(c[0], overrides.get(c[0], c[2]), c[4]) for c in CONFIGS],
               "seeds": SEEDS, "missing_checkpoints": missing, "range_or_monotonicity_problems": problems, "checks": checks},
              open(f"{args.out}/config_and_indices.json", "w"), indent=1)
    plot(agg, rows, args.out)
    report(agg, rows, missing, problems, checks, len(idx_split), n_val, args)
    print("saved to", args.out, flush=True)


def plot(agg, rows, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    STY = {"HZ_d1": ("#eb6834", "s"), "fullZZ_d1": ("#2a78d6", "o"), "fullZZ_d2": ("#0d3f8f", "h"), "fullZZ_d3": ("#7e57c2", "D"),
           "fullZZ_d4": ("#2e9e6b", "^"), "fullZZ_d5": ("#c2185b", "v"), "fullZZ_d6": ("#8d6e63", "P")}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=200); fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
    for a in agg:
        c, mk = STY[a["config"]]
        rs = [r for r in rows if r["config"] == a["config"]]
        for r in rs:
            ax.plot(ORDERS, [r[f"R_{k}"] for k in ORDERS], color=c, alpha=0.25, linewidth=0.8)
        m = [a[f"R_{k}_mean"] for k in ORDERS]; s = [a[f"R_{k}_pstd"] for k in ORDERS]
        ax.errorbar(ORDERS, m, yerr=s, color=c, marker=mk, linewidth=2, markersize=6, capsize=3,
                    label=f"{a['label']} (n={a['n_seeds']})")
    ax.set_xticks(ORDERS); ax.set_xticklabels([f"k = {k}" for k in ORDERS]); ax.set_xlim(0.8, KMAX + 0.2); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Pauli readout order (weights 1..k)"); ax.set_ylabel(r"Retained HS variation $R_k$")
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8); ax.set_axisbelow(True)
    for sd in ("top", "right"): ax.spines[sd].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout(); fig.savefig(f"{out}/fig_R_k.png", facecolor="#fcfcfb"); fig.savefig(f"{out}/fig_R_k.pdf", facecolor="#fcfcfb")


def report(agg, rows, missing, problems, checks, m, n_val, args):
    f = lambda a, k: (f"{a[k + '_mean']:.4f} ± {a[k + '_pstd']:.4f}" if a[k + "_mean"] != "" else "n/a")
    acc = lambda a, k: (f"{a[f'lin_acc_le{k}_mean']:.2f} ± {a[f'lin_acc_le{k}_pstd']:.2f} (n={a[f'lin_acc_le{k}_n']})"
                        if a[f"lin_acc_le{k}_mean"] != "" else "n/a")
    L = ["# Fidelity geometry retained by the k-order Pauli readout", "",
         f"Frozen 8-dim {ENC_NAME} NQESSL encoders (CIFAR-10 classes 0-4, pretraining epoch 100), {m} images drawn with "
         f"seed {args.subset_seed} from the existing stratified validation split ({n_val} images; indices in "
         "`config_and_indices.json`). Exact statevectors from the training-time embedding code; all orders are read from "
         "the same states. R_k is computed per seed and then summarised as mean ± population std over seeds.", "",
         "## Retained Hilbert–Schmidt variation", "",
         "| Configuration | seeds | " + " | ".join(f"R_{k}" for k in ORDERS) + " | " + " | ".join(f"R_{k} − R_{k-1}" for k in ORDERS[1:])
         + " | non-zero features (" + "/".join(f"≤{k}" for k in ORDERS) + ") |", "|---|---|" + "---|" * (2 * KMAX)]
    for a in agg:
        L.append(f"| {a['label']} | {a['n_seeds']} | " + " | ".join(f(a, f"R_{k}") for k in ORDERS) + " | "
                 + " | ".join(f(a, f"R_{k}-R_{k-1}") for k in ORDERS[1:]) + " | " + " / ".join(str(a[f"nonzero_le{k}"]) for k in ORDERS) + " |")
    L += ["", "Candidate strings: 24 (≤1), 276 (≤2), 1788 (≤3), 7458 (≤4). R_k uses all candidates; identically-zero strings do not change it.", "",
          "## Linear-evaluation accuracy of the same checkpoints and non-zero readouts (attached only where the log names the same checkpoint)", "",
          "| Configuration | " + " | ".join(f"k = {k}" for k in ORDERS) + " |", "|---|" + "---|" * KMAX]
    for a in agg:
        L.append(f"| {a['label']} | " + " | ".join(acc(a, k) for k in ORDERS) + " |")
    L += ["", "## Interpretation", "",
          "- R_k is the share of the aggregate squared Hilbert–Schmidt distance between the encoded states, "
          "Σ_{i<j} 2(1 − F_ij), that is reproduced by the order-≤k Pauli coordinates in their original (unscaled) units. "
          "It measures how much of the fidelity-induced squared-distance geometry the readout keeps.",
          "- It is not an information-theoretic retention measure: a readout can determine the state (e.g. HZ, whose state "
          "is fixed by its one-body marginals) while capturing only part of the squared-distance geometry, because the "
          "higher-order product terms are separate components of the fidelity expansion.",
          "- High linear-evaluation accuracy does not require R_k close to one; R_k says nothing about class separability.",
          "- R_k is monotone in k by construction (it adds non-negative terms). Truncated fidelity estimates for "
          "individual pairs need not improve monotonically.", "",
          "## Checks", "", "```", json.dumps(checks, indent=1), "```", ""]
    L += ["## Missing checkpoints", ""] + ([f"- `{p}`" for p in missing] or ["- none"]) + [""]
    L += ["## Range / monotonicity problems", ""] + ([f"- {p}" for p in problems] or ["- none"]) + [""]
    open(f"{args.out}/report.md", "w").write("\n".join(L))


if __name__ == "__main__":
    main()
