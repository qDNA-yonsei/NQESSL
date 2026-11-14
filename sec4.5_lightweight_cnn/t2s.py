"""
t2.py (validation-based Table 2 protocol) with the simple CNN encoder: SimCLR (nosig, noph) vs HZ embedding for
encoder output dimension d.

Pretraining (both): simple CNN (3 x [Conv3x3-BN-ReLU-MaxPool], 16/32/64 channels, global average pooling)
-> Linear(64, d), NT-Xent, Adam 1e-3, wd 1e-6, batch 32, 100 epochs, on the whole pretraining set.
  simclr : similarity = cosine of the raw d-dim output (no sigmoid, no representation layer, no projection head)
  hz     : output -> sigmoid * pi -> HZ embedding |y> = (x)_k RZ(-y_k) H |0> (d qubits, product state)
           -> similarity = fidelity = prod_k cos^2((y_k - y'_k) / 2)
Linear evaluation exactly as t2.py: simclr on the d-dim output, hz on the non-zero 1- and 2-qubit Pauli
expectations. For the product state <X_k> = cos y_k, <Y_k> = -sin y_k, <Z_k> = 0 and two-qubit expectations
factorise, so they are computed in closed form; the Z-containing ones are identically 0 and are dropped, leaving
2d + 4 C(d,2) = 2 d^2 features (t2s_fullwidth_v1.py: classifier over all 3d + 9 C(d,2) positions).

Usage: python3 -u t2s.py --dataset c10_04 --method hz --dim 16 --temperature 0.2 --seed 0
"""
import argparse
import os
import random
import time
from itertools import combinations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

DATASETS = {  # name: (torchvision dataset, classes)
    "c10_04": ("CIFAR10", range(0, 5)),
    "c10_59": ("CIFAR10", range(5, 10)),
    "c10_09": ("CIFAR10", range(0, 10)),
    "c100": ("CIFAR100", range(0, 100)),
}


# ---------------------------------------------------------------- HZ embedding (product state)
class HZEmbedding(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n
        pairs = list(combinations(range(n), 2))
        self.register_buffer("ia", torch.tensor([a for a, _ in pairs], dtype=torch.long))
        self.register_buffer("ib", torch.tensor([b for _, b in pairs], dtype=torch.long))
        # positions of the non-zero features in the full t2.py ordering: qubit k -> 3k + {X, Y};
        # pair r -> 3n + 9r + 3p + q with p, q in {X, Y}
        single = [3 * k + p for k in range(n) for p in (0, 1)]
        double = [3 * n + 9 * r + 3 * p + q for r in range(len(pairs)) for p in (0, 1) for q in (0, 1)]
        self.cols = torch.tensor(single + double, dtype=torch.long)
        self.full_dim = 3 * n + 9 * len(pairs)

    def fidelity(self, y1, y2):
        d = y1.double().unsqueeze(1) - y2.double().unsqueeze(0)
        return torch.cos(d / 2).pow(2).prod(-1)

    def pauli_features(self, y):
        """Non-zero 1- and 2-qubit Pauli expectations (full positions: self.cols)."""
        y = y.double()
        A = torch.stack([torch.cos(y), -torch.sin(y)], -1)                      # (B, n, 2): <X>, <Y>
        P = A[:, self.ia, :, None] * A[:, self.ib, None, :]                      # (B, R, 2, 2)
        return torch.cat([A.flatten(1), P.flatten(1)], 1).float()


def check_against_pennylane(n):
    import pennylane as qml
    from functools import reduce
    from itertools import product
    dev = qml.device("default.qubit", wires=n)

    def embed(x):
        for j in range(n):
            qml.Hadamard(wires=j)
            qml.RZ(-x[j], wires=j)

    ops = [reduce(lambda a, b: a @ b, [p(q) for p, q in zip(ps, qubits)])
           for m in (1, 2) for qubits in combinations(range(n), m)
           for ps in product((qml.PauliX, qml.PauliY, qml.PauliZ), repeat=m)]

    @qml.qnode(dev)
    def state(x):
        embed(x)
        return qml.state()

    @qml.qnode(dev)
    def expvals(x):
        embed(x)
        return [qml.expval(o) for o in ops]

    emb = HZEmbedding(n)
    g = torch.Generator().manual_seed(0)
    y = torch.rand(4, n, generator=g, dtype=torch.float64) * np.pi
    ref = torch.stack([torch.as_tensor(np.asarray(state(v.numpy()))) for v in y]).to(torch.complex128)
    f_err = ((ref.conj() @ ref.T).abs() ** 2 - emb.fidelity(y, y)).abs().max().item()
    full = torch.zeros(1, emb.full_dim)
    full[:, emb.cols] = emb.pauli_features(y[:1])
    e_ref = torch.tensor([[float(v) for v in expvals(y[0].numpy())]])
    e_err = (full - e_ref).abs().max().item()
    print(f"[check] HZ, {n} qubits vs PennyLane: fidelity max err {f_err:.1e}, {len(ops)} Pauli features max err {e_err:.1e}")
    assert f_err < 1e-6 and e_err < 1e-5


# ---------------------------------------------------------------- model / data
def simple_cnn_features():
    layers, c_in = [], 3
    for c_out in (16, 32, 64):
        layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        c_in = c_out
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))


class Encoder(nn.Module):
    def __init__(self, d, sigmoid):
        super().__init__()
        self.features = simple_cnn_features()
        self.fc = nn.Linear(64, d, bias=True)
        self.sigmoid = sigmoid
        for m in self.modules():  # same initialisation as t2.py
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
    train, _ = load(args.dataset, "pretrain", TwoCropsTransform(augmentation(32)))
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
            z = torch.cat([encoder(v1.to(device)), encoder(v2.to(device))])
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
def features(encoder, emb, name, split, device, workers):
    encoder.eval()
    ds, offset = load(name, split, transforms.ToTensor())
    fs, labels = [], []
    for img, label in DataLoader(ds, batch_size=512, shuffle=False, num_workers=workers):
        y = encoder(img.to(device))
        fs.append(emb.pauli_features(y) if emb is not None else y.float())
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


def linear_eval(tr, val, te, num_classes, epochs, device):
    """Train on tr; return (best validation accuracy, test accuracy at that epoch, that epoch,
    best test accuracy over all epochs, its epoch)."""
    set_seed(0)
    clf = nn.Linear(tr[0].shape[1], num_classes).to(device)
    opt = optim.Adam(clf.parameters(), lr=1e-3, weight_decay=1e-6)
    acc = lambda d: 100 * sum((clf(d[0][i:i + 4096]).argmax(1) == d[1][i:i + 4096]).sum().item()
                              for i in range(0, len(d[1]), 4096)) / len(d[1])
    best, best_test = (-1.0, 0.0, 0), (-1.0, 0)
    for epoch in range(1, epochs + 1):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * (0.1 if epoch > 60 else 1) * (0.1 if epoch > 80 else 1)
        clf.train()
        perm = torch.randperm(len(tr[0]), device=device)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            loss = nn.functional.cross_entropy(clf(tr[0][b]), tr[1][b])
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
    p.add_argument("--method", choices=["simclr", "hz"], required=True)
    p.add_argument("--dim", type=int, required=True)
    p.add_argument("--temperature", required=True, help="kept as given so that file names match the run list")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--eval_epochs", type=int, default=100)
    p.add_argument("--train_size", type=int, default=0, help="smoke tests only: use the first images")
    p.add_argument("--tag", default="", help="suffix for output files (smoke tests)")
    args = p.parse_args()
    name = f"{args.dataset}_{args.method}_d{args.dim}_tau{args.temperature}_seed{args.seed}{args.tag}"
    res_path, enc_path, state_path = f"./results/{name}.res", f"./encoders/{name}.pth", f"./ckpt/{name}.pth"
    if os.path.exists(res_path):
        print(f"{res_path} exists, nothing to do")
        return
    tau = args.temperature
    args.temperature = float(tau)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = int(os.environ.get("NUM_WORKERS", len(os.sched_getaffinity(0))))
    torch.backends.cudnn.benchmark = True
    print(f"{name}: device={device} workers={workers}")

    quantum = args.method == "hz"
    if quantum:
        check_against_pennylane(min(args.dim, 6))
    set_seed(args.seed)
    encoder = Encoder(args.dim, sigmoid=quantum).to(device)
    emb = HZEmbedding(args.dim).to(device) if quantum else None
    assert all(k.startswith(("features.", "fc.")) for k in encoder.state_dict()), "unexpected modules in the encoder"
    print(f"Encoder: simple CNN -> Linear(64, {args.dim})" + (" -> sigmoid*pi -> HZ embedding (fidelity)" if quantum
          else " (cosine); sigmoid: no, representation layer: no, projection head: no"))

    if os.path.exists(enc_path):
        encoder.load_state_dict(torch.load(enc_path, map_location=device))
        print(f"Loaded {enc_path}")
    else:
        pretrain(encoder, emb, args, device, workers, state_path)
        torch.save(encoder.state_dict(), enc_path)
        os.remove(state_path)

    f_train, l_train = features(encoder, emb, args.dataset, "train", device, workers)
    f_test, l_test = features(encoder, emb, args.dataset, "test", device, workers)
    tr, va = validation_split(l_train)
    tr, va = tr.to(device), va.to(device)
    f_tr, f_va = f_train[tr], f_train[va]
    del f_train
    print(f"Linear evaluation: {f_tr.shape[1]} features, train {tr.sum().item()}, "
          f"validation {va.sum().item()}, test {len(l_test)}")
    val_acc, test_acc, epoch, best_test, best_epoch = linear_eval(
        (f_tr, l_train[tr]), (f_va, l_train[va]), (f_test, l_test), len(DATASETS[args.dataset][1]), args.eval_epochs,
        device)
    print(f"T2_RESULT {name}: validation {val_acc:.2f}%, test {test_acc:.2f}% (epoch {epoch}), best test {best_test:.2f}% (epoch {best_epoch})")
    with open(res_path, "w") as f:
        f.write(f"{args.dataset} {args.method} {args.dim} {tau} {args.seed} {val_acc:.2f} {test_acc:.2f} {epoch} {best_test:.2f} {best_epoch}\n")


if __name__ == "__main__":
    main()
