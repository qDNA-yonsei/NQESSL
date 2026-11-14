"""
eval_o3.py: linear evaluation of a trained simple-CNN encoder (ZZ3 from t2z.py / t2z16.py or HZ from t2s.py)
on Pauli readouts of order <= 2 and <= 3 (all Pauli strings of weight 1, 2, 3).
  zz3: 3n + 9 C(n,2) + 27 C(n,3) = 16248 features at n = 16, from 1-, 2- and 3-qubit reduced density matrices
  hz : product state, Z-containing strings vanish: 2n + 4 C(n,2) + 8 C(n,3) = 4992 non-zero features (closed form)
Linear evaluation, validation split and splits exactly as t2z16.py. Writes results/{name}_r{2,3}.res (t2z16 format).
Usage: python3 -u eval_o3.py --method zz3 --encoder /path/c10_09_zz3_d16_tau0.1_seed0.pth
"""
import argparse
import os
import sys
from itertools import combinations

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from t2z16 import DATASETS, Encoder, ZZEmbedding, linear_eval, load, validation_split  # noqa: E402


def rdm_features(psi, n, order):
    """psi (B, 2^n) complex64 -> Pauli expectations of weight 1..order, ordered by weight, then qubit subsets in
    combinations order, then P in X, Y, Z (first qubit slowest)."""
    P1 = torch.tensor([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=psi.dtype, device=psi.device)
    Pk = [None, P1]
    for _ in range(2, order + 1):
        Pk.append(torch.stack([torch.kron(p, q) for p in Pk[-1] for q in P1]))
    b = psi.shape[0]
    T = psi.view(b, *(2,) * n)
    f = []
    for m in range(1, order + 1):
        for qs in combinations(range(n), m):
            M = T.movedim(tuple(q + 1 for q in qs), tuple(range(1, m + 1))).reshape(b, 2 ** m, -1)
            rho = M @ M.conj().transpose(1, 2)                                            # rho_ij = sum psi_i psi_j*
            f.append(torch.einsum("bij,pji->bp", rho, Pk[m]).real)
    return torch.cat(f, 1)


def hz_features(y, order):
    """Closed-form non-zero Pauli expectations of (x)_k RZ(-y_k) H|0>: products of <X_k> = cos y_k, <Y_k> = -sin y_k."""
    y = y.double()
    A = torch.stack([torch.cos(y), -torch.sin(y)], -1)                                    # (B, n, 2)
    n = y.shape[1]
    f = [A.flatten(1)]
    for m in range(2, order + 1):
        for qs in combinations(range(n), m):
            v = A[:, qs[0]]
            for q in qs[1:]:
                v = (v[:, :, None] * A[:, q][:, None, :]).flatten(1)
            f.append(v)
    return torch.cat(f, 1).float()


def n_feat(method, n, order):
    from math import comb
    return sum((3 if method != "hz" else 2) ** m * comb(n, m) for m in range(1, order + 1))


def self_check():
    """3-qubit readout vs PennyLane (ZZ3, 6 qubits) and HZ closed form vs the generic RDM routine (6 qubits)."""
    import pennylane as qml
    from functools import reduce
    from itertools import product
    n = 6
    g = torch.Generator().manual_seed(0)
    y = torch.rand(2, n, generator=g, dtype=torch.float64) * np.pi
    dev = qml.device("default.qubit", wires=n)
    names = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}
    ops = [reduce(lambda a, c: a @ c, [names[p](q) for p, q in zip(ps, qs)])
           for m in (1, 2, 3) for qs in combinations(range(n), m) for ps in product("XYZ", repeat=m)]

    @qml.qnode(dev)
    def expvals(x, depth=3):
        for _ in range(depth):
            for j in range(n):
                qml.Hadamard(wires=j)
                qml.RZ(-x[j], wires=j)
            for a, c in [(k, k + 1) for k in range(n - 1)] + [(n - 1, 0)]:
                qml.CNOT(wires=[a, c])
                qml.RZ(-(np.pi - x[a]) * (np.pi - x[c]), wires=c)
                qml.CNOT(wires=[a, c])
        return [qml.expval(o) for o in ops]

    ref = torch.tensor([[float(v) for v in expvals(v.numpy())] for v in y])
    ours = rdm_features(ZZEmbedding(n, 3).state(y), n, 3).double()
    e1 = (ours - ref).abs().max().item()
    # HZ: product statevector -> generic routine -> keep the X/Y-only strings
    h = torch.tensor([1.0, 1.0], dtype=torch.complex128) / np.sqrt(2)
    psi = []
    for v in y:
        s = torch.ones(1, dtype=torch.complex128)
        for k in range(n):
            s = torch.kron(s, h * torch.exp(-0.5j * -v[k] * torch.tensor([1.0, -1.0])))  # RZ(-y) = diag(e^{iy/2}, e^{-iy/2})
        psi.append(s)
    full = rdm_features(torch.stack(psi).to(torch.complex64), n, 3).double()
    keep = [i for i, (m, qs, ps) in enumerate((m, qs, ps) for m in (1, 2, 3) for qs in combinations(range(n), m)
                                              for ps in product("XYZ", repeat=m)) if "Z" not in ps]
    e2 = (full[:, keep] - hz_features(y, 3).double()).abs().max().item()
    print(f"[check] order-3 readout: ZZ3 vs PennyLane max err {e1:.1e} ({len(ops)} features); "
          f"HZ closed form vs statevector max err {e2:.1e} ({len(keep)} features)")
    assert e1 < 1e-5 and e2 < 1e-5


@torch.no_grad()
def features(encoder, method, emb, name, split, device, workers, chunk=32):
    encoder.eval()
    ds, offset = load(name, split, transforms.ToTensor())
    fs, labels = [], []
    for img, label in DataLoader(ds, batch_size=512, shuffle=False, num_workers=workers):
        y = encoder(img.to(device))
        for i in range(0, len(y), chunk):
            fs.append(hz_features(y[i:i + chunk], 3) if method == "hz"
                      else rdm_features(emb.state(y[i:i + chunk]), emb.n, 3).float())
        labels.append(label - offset)
    return torch.cat(fs), torch.cat(labels).to(device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["zz3", "hz"], required=True)
    p.add_argument("--encoder", required=True, help="{dataset}_{method}_d{D}_tau{T}_seed{S}.pth")
    p.add_argument("--eval_epochs", type=int, default=100)
    args = p.parse_args()
    name = os.path.basename(args.encoder)[:-4]
    parts = name.split("_")
    dataset = "_".join(parts[:-4])
    dim, tau, seed = int(parts[-3][1:]), parts[-2][3:], int(parts[-1][4:])
    res = {r: f"./results/{name}_r{r}.res" for r in (2, 3)}
    if all(os.path.exists(f) for f in res.values()):
        print(f"{name}: results exist")
        return
    device = torch.device("cuda")
    workers = int(os.environ.get("NUM_WORKERS", 3))
    self_check()
    encoder = Encoder(dim, sigmoid=True).to(device)
    encoder.load_state_dict(torch.load(args.encoder, map_location=device))
    emb = None if args.method == "hz" else ZZEmbedding(dim, 3).to(device)
    f_train, l_train = features(encoder, args.method, emb, dataset, "train", device, workers)
    f_test, l_test = features(encoder, args.method, emb, dataset, "test", device, workers)
    tr, va = validation_split(l_train)
    tr, va = tr.to(device), va.to(device)
    for r in (2, 3):
        k = n_feat(args.method, dim, r)
        val_acc, test_acc, epoch, best_test, best_epoch = linear_eval(
            (f_train[tr, :k], l_train[tr]), (f_train[va, :k], l_train[va]), (f_test[:, :k], l_test),
            len(DATASETS[dataset][1]), args.eval_epochs, device)
        print(f"T2_RESULT {name} readout order {r} ({k} features): validation {val_acc:.2f}%, test {test_acc:.2f}% "
              f"(epoch {epoch}), best test {best_test:.2f}% (epoch {best_epoch})", flush=True)
        with open(res[r], "w") as f:
            f.write(f"{dataset} {args.method}_r{r} {dim} {tau} {seed} {val_acc:.2f} {test_acc:.2f} {epoch} "
                    f"{best_test:.2f} {best_epoch} features={k}\n")


if __name__ == "__main__":
    main()
