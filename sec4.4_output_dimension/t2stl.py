"""
ResNet-18, STL-10 (Table 3): SimCLR (no sigmoid, no projection head) vs HZ for encoder output dimension d.

Pretraining (both): ResNet-18 -> Linear(512, d), NT-Xent, Adam 1e-3, wd 1e-6, batch 32, 100 epochs, on the whole
pretraining set (CIFAR: all training images of the selected classes, labels unused; STL-10: unlabeled split).
  simclr : similarity = cosine of the raw d-dim output (no sigmoid, no representation layer, no projection head)
  nqessl_hz : output -> sigmoid * pi -> HZ embedding (Z terms only, product state) -> similarity = fidelity;
           readout = the Z-free 1- and 2-qubit Pauli expectations (<X>, <Y>, XX, XY, YX, YY), the only non-zero ones
Linear evaluation: frozen features (simclr: the d-dim output; nqessl_hz: the 2 d^2 Pauli expectations), linear
classifier, Adam 1e-3, wd 1e-6, batch 256, 100 epochs, lr x0.1 at 60/80. A stratified 10% of the labeled training
set (fixed split, seed 0) is held out for validation; the classifier is trained on the other 90%. tau is chosen by
the best validation accuracy; the reported test accuracy is the best test accuracy over the classifier epochs
(the .res file also keeps the test accuracy at the best-validation epoch).

nqessl_hz uses the closed form of the HZ product state (HZEmbedding, as in t2s.py) instead of the 2^d state
vector, so that d = 16 ... 512 are feasible: fidelity
prod_k cos^2((y_k - y'_k) / 2), <X_k> = cos y_k, <Y_k> = -sin y_k, two-qubit expectations as products, in the same
feature order as Embedding.pauli_features(no_z=True) (checked against it and against PennyLane at startup). For
d > 128 the d-dim angles are stored and the 2 d^2 features are computed per mini-batch in the linear evaluation.

Usage: python3 -u t2stl.py --dataset stl10 --method nqessl_hz --dim 64 --temperature 0.2 --seed 0
"""
import argparse
import os
import random
import time
from itertools import combinations, product

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

DATASETS = {  # name: (torchvision dataset, classes)
    "c10_04": ("CIFAR10", range(0, 5)),
    "c10_59": ("CIFAR10", range(5, 10)),
    "c10_09": ("CIFAR10", range(0, 10)),
    "c100": ("CIFAR100", range(0, 100)),
    "stl10": ("STL10", range(0, 10)),
}


# ---------------------------------------------------------------- quantum embedding
class Embedding(nn.Module):
    """HZ embedding as a 2^n state vector, |y> = D(y) H^{(x)n} |0> with Z terms y_a/2 only (a product state); the
    reference for the closed form HZEmbedding in the start-up checks."""

    def __init__(self, n):
        super().__init__()
        self.n = n
        idx = torch.arange(2 ** n)
        bits = ((idx.unsqueeze(1) >> (n - 1 - torch.arange(n))) & 1).float()  # wire 0 = MSB (PennyLane)
        self.register_buffer("Z", 1 - 2 * bits)

    def states(self, y):
        y, Z = y.double(), self.Z.double()
        phase = y @ Z.T / 2
        return torch.exp(1j * phase) / np.sqrt(2 ** self.n)

    def fidelity(self, y1, y2):
        s1, s2 = self.states(y1), self.states(y2)
        return (s1.conj() @ s2.T).abs() ** 2

    def pauli_features(self, y, k=2, no_z=False):
        """<P_1 (x) ... (x) P_m> for every m-qubit subset (m <= k), P_i in {X, Y, Z}: sum_m C(n, m) 3^m features.
        no_z: only strings without a Z factor (P_i in {X, Y}: sum_m C(n, m) 2^m features), the non-zero ones for HZ."""
        psi = self.states(y).reshape(-1, *([2] * self.n))
        feats = []
        for m in range(1, min(k, self.n) + 1):
            P = pauli_strings(m, y.device)
            if no_z:
                P = P[[i for i, ps in enumerate(product(range(3), repeat=m)) if 2 not in ps]]  # same order as pauli_strings
            for qubits in combinations(range(self.n), m):
                t = psi.movedim(tuple(q + 1 for q in qubits), tuple(range(1, m + 1)))
                t = t.reshape(psi.shape[0], 2 ** m, -1)
                rho = t @ t.conj().transpose(1, 2)                           # reduced density matrix
                feats.append(torch.einsum("bij,pji->bp", rho, P).real)
        return torch.cat(feats, 1).float()


class HZEmbedding(nn.Module):
    """HZ embedding in closed form (product state |y> = (x)_k RZ(-y_k) H |0>, = Embedding(n))."""

    def __init__(self, n):
        super().__init__()
        self.n = n
        pairs = list(combinations(range(n), 2))
        self.register_buffer("ia", torch.tensor([a for a, _ in pairs], dtype=torch.long))
        self.register_buffer("ib", torch.tensor([b for _, b in pairs], dtype=torch.long))

    def fidelity(self, y1, y2):
        d = y1.double().unsqueeze(1) - y2.double().unsqueeze(0)
        return torch.cos(d / 2).pow(2).prod(-1)

    def pauli_features(self, y, k=2, no_z=True):
        """Z-free 1- and 2-qubit Pauli expectations: per qubit <X>, <Y>; per pair a < b XX, XY, YX, YY (2 d^2)."""
        y = y.double()
        A = torch.stack([torch.cos(y), -torch.sin(y)], -1)                      # (B, n, 2): <X>, <Y>
        P = A[:, self.ia, :, None] * A[:, self.ib, None, :]                      # (B, R, 2, 2)
        return torch.cat([A.flatten(1), P.flatten(1)], 1).float()


def check_hz(n):
    """HZEmbedding against the state-vector Embedding(n) (itself checked against PennyLane)."""
    ref, emb = Embedding(n), HZEmbedding(n)
    g = torch.Generator().manual_seed(0)
    y = torch.rand(8, n, generator=g, dtype=torch.float64) * np.pi
    f_err = (ref.fidelity(y, y) - emb.fidelity(y, y)).abs().max().item()
    e_err = (ref.pauli_features(y, no_z=True) - emb.pauli_features(y)).abs().max().item()
    print(f"[check] closed-form HZ, {n} qubits vs state vector: fidelity max err {f_err:.1e}, "
          f"{2 * n * n} Pauli features max err {e_err:.1e}")
    assert f_err < 1e-10 and e_err < 1e-6


def pauli_strings(m, device):
    P1 = torch.tensor([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]],
                      dtype=torch.complex128, device=device)
    P = P1
    for _ in range(m - 1):
        P = torch.einsum("pij,qkl->pqikjl", P, P1).reshape(P.shape[0] * 3, P.shape[1] * 2, P.shape[2] * 2)
    return P


def check_against_pennylane(n):
    import pennylane as qml
    from functools import reduce
    dev = qml.device("default.qubit", wires=n)

    def embed(x):  # gate sequence of Unitary.ZZEmbedding_dim{n}_qubit{n}_layer1 without the ZZ part (HZ)
        for j in range(n):
            qml.Hadamard(wires=j)
        for j in range(n):
            qml.RZ(-x[j], wires=j)

    paulis = (qml.PauliX, qml.PauliY)
    ops = [reduce(lambda a, b: a @ b, [p(q) for p, q in zip(ps, qubits)])
           for m in range(1, min(2, n) + 1) for qubits in combinations(range(n), m)
           for ps in product(paulis, repeat=m)]

    @qml.qnode(dev)
    def state(x):
        embed(x)
        return qml.state()

    @qml.qnode(dev)
    def expvals(x):
        embed(x)
        return [qml.expval(o) for o in ops]

    emb = Embedding(n)
    g = torch.Generator().manual_seed(0)
    y = torch.rand(4, n, generator=g, dtype=torch.float64) * np.pi
    ref = torch.stack([torch.as_tensor(np.asarray(state(v.numpy()))) for v in y]).to(torch.complex128)
    f_err = ((ref.conj() @ ref.T).abs() ** 2 - emb.fidelity(y, y)).abs().max().item()
    e_ref = torch.tensor([[float(v) for v in expvals(y[0].numpy())]])
    e_err = (emb.pauli_features(y[:1], no_z=True) - e_ref).abs().max().item()
    print(f"[check] {n} qubits (HZ) vs PennyLane: fidelity max err {f_err:.1e}, "
          f"{len(ops)} Pauli features max err {e_err:.1e}")
    assert f_err < 1e-6 and e_err < 1e-5
    # the dropped (Z-containing) expectations of a HZ product state are exactly zero
    full, kept = emb.pauli_features(y), emb.pauli_features(y, no_z=True)
    z_max = (full.abs().sum() - kept.abs().sum()).item()
    print(f"[check] sum |<P>| over the dropped Z-containing strings: {z_max:.1e}")
    assert z_max < 1e-5


# ---------------------------------------------------------------- model / data
class Encoder(nn.Module):
    def __init__(self, d, sigmoid):
        super().__init__()
        resnet = models.resnet18(weights=None)
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        self.fc = nn.Linear(512, d, bias=True)
        self.sigmoid = sigmoid
        for m in self.modules():  # same initialisation as the original training scripts
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        y = self.fc(self.features(x).flatten(1))
        return torch.sigmoid(y) * np.pi if self.sigmoid else y


class TwoCropsTransform:
    def __init__(self, t):
        self.t = t

    def __call__(self, x):
        return [self.t(x), self.t(x)]


def augmentation(size):
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.2, 1.0)),
        transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
    ])


def load(name, split, transform):
    """split: pretrain / train / test. Returns the dataset restricted to the selected classes and the class offset."""
    kind, classes = DATASETS[name]
    if kind == "STL10":
        stl_split = {"pretrain": "unlabeled", "train": "train", "test": "test"}[split]
        return datasets.STL10("./data", split=stl_split, transform=transform), 0
    ds = getattr(datasets, kind)("./data", train=split != "test", transform=transform)
    if len(classes) < len(ds.classes):
        ds = Subset(ds, [i for i, t in enumerate(ds.targets) if t in classes])
    return ds, classes[0]


def ntxent(sim, tau):
    n = sim.shape[0] // 2
    sim = (sim.float() / tau).masked_fill(torch.eye(2 * n, dtype=torch.bool, device=sim.device), float("-inf"))
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(n)]).to(sim.device)
    return nn.functional.cross_entropy(sim, target)


def similarity(z, emb):
    if emb is not None:
        return emb.fidelity(z, z)
    z = nn.functional.normalize(z, dim=1)
    return z @ z.T


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pretrain(encoder, emb, args, device, workers, state_path):
    optimizer = optim.Adam(encoder.parameters(), lr=1e-3, weight_decay=1e-6)
    size = 96 if args.dataset == "stl10" else 32
    train, _ = load(args.dataset, "pretrain", TwoCropsTransform(augmentation(size)))
    if args.train_size:
        train = Subset(train, range(min(args.train_size, len(train))))
    loader = DataLoader(train, batch_size=32, shuffle=True, num_workers=workers, pin_memory=True,
                        persistent_workers=workers > 0)
    start_epoch = 1
    if os.path.exists(state_path):  # continue an interrupted run
        state = torch.load(state_path, map_location=device)
        encoder.load_state_dict(state["encoder"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = state["epoch"] + 1
        print(f"Resumed from epoch {state['epoch']}")
    print(f"Pretraining on {len(train)} images")
    start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        encoder.train()
        total = 0
        for (v1, v2), _ in loader:
            z = encoder(torch.cat([v1, v2]).to(device)) if args.joint_forward else \
                torch.cat([encoder(v1.to(device)), encoder(v2.to(device))])
            loss = ntxent(similarity(z, emb), args.temperature)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"Epoch [{epoch}/{args.epochs}], Average Loss: {total / len(loader):.4f}, "
              f"Elapsed: {(time.time() - start) / 60:.1f} min", flush=True)
        torch.save({"encoder": encoder.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch},
                   state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)


@torch.no_grad()
def features(encoder, emb, name, split, device, workers, lazy=False):
    """lazy: return the d-dim angles; the Pauli features are then computed per mini-batch in linear_eval."""
    encoder.eval()
    ds, offset = load(name, split, transforms.ToTensor())
    fs, labels = [], []
    for img, label in DataLoader(ds, batch_size=512, shuffle=False, num_workers=workers):
        y = encoder(img.to(device))
        fs.append(emb.pauli_features(y) if emb is not None and not lazy else y.float())
        labels.append(label - offset)
    return torch.cat(fs), torch.cat(labels).to(device)


def validation_split(labels, frac=0.1, seed=0):
    """Stratified hold-out of the labeled training set; the same split for every run."""
    g = torch.Generator().manual_seed(seed)
    labels = labels.cpu()
    val = []
    for c in labels.unique():
        idx = (labels == c).nonzero().flatten()
        val.append(idx[torch.randperm(len(idx), generator=g)[:round(frac * len(idx))]])
    mask = torch.zeros(len(labels), dtype=torch.bool)
    mask[torch.cat(val)] = True
    return ~mask, mask


def linear_eval(tr, val, te, num_classes, epochs, device, fmap=None):
    """Train on tr; return (best validation accuracy, test accuracy at that epoch, that epoch,
    best test accuracy over all epochs, its epoch). fmap: per-batch feature map applied to the stored inputs."""
    f = fmap if fmap is not None else (lambda x: x)
    set_seed(0)
    clf = nn.Linear(f(tr[0][:1]).shape[1], num_classes).to(device)
    opt = optim.Adam(clf.parameters(), lr=1e-3, weight_decay=1e-6)
    if fmap is None:
        acc = lambda d: 100 * (clf(d[0]).argmax(1) == d[1]).float().mean().item()
    else:
        acc = lambda d: 100 * sum((clf(f(d[0][i:i + 256])).argmax(1) == d[1][i:i + 256]).sum().item()
                                  for i in range(0, len(d[1]), 256)) / len(d[1])
    best, best_test = (-1.0, 0.0, 0), (-1.0, 0)
    for epoch in range(1, epochs + 1):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * (0.1 if epoch > 60 else 1) * (0.1 if epoch > 80 else 1)
        clf.train()
        perm = torch.randperm(len(tr[0]), device=device)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            loss = nn.functional.cross_entropy(clf(f(tr[0][b])), tr[1][b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        clf.eval()
        with torch.no_grad():
            v = acc(val)
            t = acc(te)
            if v > best[0]:
                best = (v, t, epoch)
            if t > best_test[0]:
                best_test = (t, epoch)
    return best + best_test


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(DATASETS), required=True)
    p.add_argument("--method", choices=["simclr", "nqessl_hz"], required=True,
                   help="nqessl_hz: HZ embedding with the Z-free 2-qubit Pauli readout")
    p.add_argument("--dim", type=int, required=True)
    p.add_argument("--temperature", required=True, help="kept as given so that file names match the run list")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--eval_epochs", type=int, default=100)
    p.add_argument("--train_size", type=int, default=0, help="smoke tests only: use the first images")
    p.add_argument("--joint_forward", action="store_true",
                   help="one forward pass for both views (BatchNorm over 64 images); default: two passes as in the paper code")
    p.add_argument("--tag", default="", help="suffix for output files (smoke tests)")
    p.add_argument("--reeval", action="store_true",
                   help="redo the linear evaluation of a finished run from its saved encoder (adds the best-test columns)")
    args = p.parse_args()
    name = f"{args.dataset}_{args.method}_d{args.dim}_tau{args.temperature}_seed{args.seed}{args.tag}"
    res_path, enc_path, state_path = f"./results/{name}.res", f"./encoders/{name}.pth", f"./ckpt/{name}.pth"
    if os.path.exists(res_path) and not (args.reeval and len(open(res_path).read().split()) < 10):
        print(f"{res_path} exists, nothing to do")
        return
    tau = args.temperature
    args.temperature = float(tau)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = int(os.environ.get("NUM_WORKERS", len(os.sched_getaffinity(0))))
    torch.backends.cudnn.benchmark = True
    print(f"{name}: device={device} workers={workers}")

    quantum = args.method != "simclr"
    lazy = quantum and args.dim > 128
    if quantum:
        check_against_pennylane(min(args.dim, 6))
        check_hz(min(args.dim, 8))
    set_seed(args.seed)
    encoder = Encoder(args.dim, sigmoid=quantum).to(device)
    emb = HZEmbedding(args.dim).to(device) if quantum else None
    # no projection head / representation layer: the loss acts directly on the d-dim output of fc
    assert all(k.startswith(("features.", "fc.")) for k in encoder.state_dict()), "unexpected modules in the encoder"
    print(f"Encoder: ResNet-18 -> Linear(512, {args.dim})" + (" -> sigmoid*pi -> HZ embedding (fidelity)" if quantum
          else " (cosine); sigmoid: no, representation layer: no, projection head: no"))

    if os.path.exists(enc_path):
        encoder.load_state_dict(torch.load(enc_path, map_location=device))
        print(f"Loaded {enc_path}")
    else:
        pretrain(encoder, emb, args, device, workers, state_path)
        torch.save(encoder.state_dict(), enc_path)
        os.remove(state_path)

    f_train, l_train = features(encoder, emb, args.dataset, "train", device, workers, lazy)
    f_test, l_test = features(encoder, emb, args.dataset, "test", device, workers, lazy)
    tr, va = validation_split(l_train)
    tr, va = tr.to(device), va.to(device)
    n_feat = 2 * args.dim ** 2 if lazy else f_train.shape[1]
    print(f"Linear evaluation: {n_feat} features{' (computed per mini-batch)' if lazy else ''}, train {tr.sum().item()}, "
          f"validation {va.sum().item()}, test {len(l_test)}")
    val_acc, test_acc, epoch, best_test, best_epoch = linear_eval((f_train[tr], l_train[tr]), (f_train[va], l_train[va]), (f_test, l_test),
                                           len(DATASETS[args.dataset][1]), args.eval_epochs, device,
                                           fmap=emb.pauli_features if lazy else None)
    print(f"T2_RESULT {name}: validation {val_acc:.2f}%, test {test_acc:.2f}% (epoch {epoch}), best test {best_test:.2f}% (epoch {best_epoch})")
    line = f"{args.dataset} {args.method} {args.dim} {tau} {args.seed} {val_acc:.2f} {test_acc:.2f} {epoch} {best_test:.2f} {best_epoch}"
    if args.reeval and os.path.exists(res_path):
        # keep the stored validation-based columns (tau was selected with them); only add the best-test columns
        old = open(res_path).read().split()
        print(f"re-evaluation: stored validation / test {old[5]} / {old[6]}, recomputed {val_acc:.2f} / {test_acc:.2f}")
        line = " ".join(old[:8] + [f"{best_test:.2f}", str(best_epoch)])
    with open(res_path, "w") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    main()
