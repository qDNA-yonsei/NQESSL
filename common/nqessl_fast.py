"""
NQESSL ablation of the ZZ feature embedding (l = 1, 8 qubits) - training + 2-qubit Pauli linear evaluation.

Variants (diagonal phases after H^{(x)8}; |y> = D(y) H^{(x)8} |0>):
  full     : Z terms y_a/2 + ring ZZ terms (pi - y_a)(pi - y_b)/2      (= Unitary.ZZEmbedding_1, ring ZZ l = 1)
  HZ     : Z terms only (HZ product state; fidelity = prod_a cos^2((y_a - y'_a)/2))

Exact state-vector simulation in torch (checked against PennyLane at start-up). Training follows
nqessl_train.py (ResNet-18 -> 8 -> sigmoid*pi, NT-Xent with fidelity / tau, Adam 1e-3, wd 1e-6, batch 32,
100 epochs). Evaluation follows nqessl_eval.py (276 one- and two-qubit Pauli expectations, linear classifier,
Adam 1e-3, wd 1e-6, batch 256, 100 epochs, lr x0.1 at 60/80, best test accuracy); the frozen features are
computed once since evaluation uses no augmentation.

Usage: python3 -u nqessl_ablation.py --variant HZ --temperature 0.2 --seed 0

nqessl_fast.py: nqessl_ablation.py plus checkpoints every 5 epochs (--ckpt_dir/epE.pth), the full state of the
last epoch (--ckpt_dir/state_last.pth) and --resume for exact continuation.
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
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, models, transforms

from resume_utils import save_state, load_state, checkpoint_due

N = 8
VARIANTS = ("full", "HZ")
RING = [(k, k + 1) for k in range(N - 1)] + [(N - 1, 0)]


# ---------------------------------------------------------------- quantum embedding
class Embedding(nn.Module):
    def __init__(self, variant):
        super().__init__()
        idx = torch.arange(2 ** N)
        bits = ((idx.unsqueeze(1) >> (N - 1 - torch.arange(N))) & 1).float()  # wire 0 = MSB (PennyLane)
        self.register_buffer("Z", 1 - 2 * bits)                                  # (256, 8)
        self.variant = variant

    def phases(self, y):
        y, Z = y.double(), self.Z.double()
        phase = torch.zeros(y.shape[0], 2 ** N, device=y.device, dtype=torch.float64)
        phase = phase + y @ Z.T / 2
        if self.variant == "full":
            for a, b in RING:
                c = (np.pi - y[:, a]) * (np.pi - y[:, b])
                phase = phase + c.unsqueeze(1) * (Z[:, a] * Z[:, b]).unsqueeze(0) / 2
        return phase

    def states(self, y):
        # H^{(x)8}|0> is the uniform superposition, so |y> = exp(i phase) / sqrt(256)
        return torch.exp(1j * self.phases(y)) / np.sqrt(2 ** N)

    def fidelity(self, y1, y2):
        s1, s2 = self.states(y1), self.states(y2)
        return (s1.conj() @ s2.T).abs() ** 2

    def pauli_features(self, y, k=2):
        """k-qubit Pauli representation: <P_1 (x) ... (x) P_m> for every m-qubit subset (m <= k),
        P_i in {X, Y, Z}; sum_m C(8, m) 3^m features (k=2: 276, k=3: 1788, k=4: 7458), cf. Eq. (7)."""
        psi = self.states(y.double()).reshape(-1, *([2] * N))
        feats = []
        for m in range(1, k + 1):
            P = pauli_strings(m, y.device)                                   # (3^m, 2^m, 2^m)
            for qubits in combinations(range(N), m):
                t = psi.movedim(tuple(q + 1 for q in qubits), tuple(range(1, m + 1)))
                t = t.reshape(psi.shape[0], 2 ** m, -1)
                rho = t @ t.conj().transpose(1, 2)                           # reduced density matrix
                feats.append(torch.einsum("bij,pji->bp", rho, P).real)
        return torch.cat(feats, 1).float()


def pauli_strings(m, device):
    P1 = torch.tensor([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]],
                      dtype=torch.complex128, device=device)
    P = P1
    for _ in range(m - 1):
        P = torch.einsum("pij,qkl->pqikjl", P, P1).reshape(P.shape[0] * 3, P.shape[1] * 2, P.shape[2] * 2)
    return P


def check_against_pennylane(k=2):
    import pennylane as qml
    import Unitary
    from functools import reduce
    from itertools import product
    dev = qml.device("default.qubit", wires=N)

    @qml.qnode(dev)
    def fid(x1, x2):
        Unitary.ZZEmbedding_1(x1)
        Unitary.ZZEmbedding_inverse_1(x2)
        return qml.probs()

    # same ordering as Embedding.pauli_features
    ops = [reduce(lambda a, b: a @ b, [p(q) for p, q in zip(ps, qubits)])
           for m in range(1, k + 1) for qubits in combinations(range(N), m)
           for ps in product((qml.PauliX, qml.PauliY, qml.PauliZ), repeat=m)]

    @qml.qnode(dev)
    def expvals(x):
        Unitary.ZZEmbedding_1(x)
        return [qml.expval(o) for o in ops]

    emb = Embedding("full")
    g = torch.Generator().manual_seed(0)
    y1, y2 = torch.rand(3, N, generator=g, dtype=torch.float64) * np.pi, torch.rand(3, N, generator=g, dtype=torch.float64) * np.pi
    f_ours = emb.fidelity(y1, y2).diag()
    f_ref = torch.tensor([float(fid(y1[i].numpy(), y2[i].numpy())[0]) for i in range(3)], dtype=torch.float64)
    e_ours = emb.pauli_features(y1[:1], k)
    e_ref = torch.tensor([[float(v) for v in expvals(y1[0].numpy())]])
    print(f"[check] fidelity max err {(f_ours - f_ref).abs().max().item():.1e}, "
          f"{k}-qubit Pauli features ({len(ops)}) max err {(e_ours - e_ref).abs().max().item():.1e}")


# ---------------------------------------------------------------- model / data
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = models.resnet18(weights=None)
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        self.fc = nn.Linear(512, N, bias=True)

    def forward(self, x):
        return torch.sigmoid(self.fc(self.features(x).flatten(1))) * np.pi


class TwoCropsTransform:
    def __init__(self, t):
        self.t = t

    def __call__(self, x):
        return [self.t(x), self.t(x)]


AUG = transforms.Compose([
    transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),
    transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
    transforms.RandomGrayscale(p=0.2),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
])
AUG_STL = transforms.Compose([                                     # STL-10 (96 x 96), as in the paper's appendix
    transforms.RandomResizedCrop(96, scale=(0.2, 1.0)),
    transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
    transforms.RandomGrayscale(p=0.2),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
])


def ntxent_fidelity(emb, z_i, z_j, tau):
    n = z_i.shape[0]
    z = torch.cat([z_i, z_j])
    sim = emb.fidelity(z, z).float() / tau
    sim = sim.masked_fill(torch.eye(2 * n, dtype=torch.bool, device=z.device), float("-inf"))
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(n)]).to(z.device)
    return nn.functional.cross_entropy(sim, target)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def encoder_outputs(encoder, dataset, device, workers):
    encoder.eval()
    """Frozen-encoder outputs y and labels (Pauli features for each k are computed from these)."""
    ys, labels = [], []
    for img, label in DataLoader(dataset, batch_size=512, shuffle=False, num_workers=workers):
        ys.append(encoder(img.to(device)).double().cpu())
        labels.append(label)
    return torch.cat(ys), torch.cat(labels)


def cifar_name(classes):
    return "STL10" if classes == "stl10" else "CIFAR100" if classes == "0-99" else "CIFAR10"


def cifar(classes, train, transform, pretrain=False):
    """Labelled train (train=True) / test split; classes = "stl10": STL-10 (pretrain=True: its unlabeled split)."""
    if classes == "stl10":
        return datasets.STL10("./data", split="unlabeled" if pretrain else "train" if train else "test",
                              transform=transform, download=False)
    dataset = datasets.CIFAR100 if classes == "0-99" else datasets.CIFAR10
    return dataset("./data", train=train, transform=transform, download=True)


def class_subset(dataset, classes):
    if classes in ("0-9", "0-99", "stl10"):
        return dataset
    if classes == "5-9":                                           # CIFAR-10 classes 5-9, relabelled 0-4
        dataset.target_transform = lambda t: t - 5
        return torch.utils.data.Subset(dataset, [i for i, t in enumerate(dataset.targets) if t >= 5])
    keep = [i for i, t in enumerate(dataset.targets) if t < 5]   # "0-4"
    return torch.utils.data.Subset(dataset, keep)


def linear_eval(feat_train, feat_test, num_classes, epochs, device):
    """Linear evaluation protocol of nqessl_eval.py on precomputed features; returns best test accuracy."""
    set_seed(0)
    clf = nn.Linear(feat_train.tensors[0].shape[1], num_classes).to(device)
    opt = optim.Adam(clf.parameters(), lr=1e-3, weight_decay=1e-6)
    best_acc, best_epoch = 0.0, 0
    for epoch in range(epochs):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * (0.1 if epoch >= 60 else 1) * (0.1 if epoch >= 80 else 1)
        clf.train()
        for x, y in DataLoader(feat_train, batch_size=256, shuffle=True):
            loss = nn.functional.cross_entropy(clf(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        clf.eval()
        with torch.no_grad():
            correct = sum((clf(x.to(device)).argmax(1) == y.to(device)).sum().item()
                          for x, y in DataLoader(feat_test, batch_size=1024))
        acc = 100 * correct / len(feat_test)
        if acc > best_acc:
            best_acc, best_epoch = acc, epoch + 1
    return best_acc, best_epoch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--temperature", type=float, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--ckpt_dir", default=None, help="save epE.pth every 5 epochs and state_last.pth every epoch")
    p.add_argument("--resume", action="store_true", help="continue from <ckpt_dir>/state_last.pth")
    p.add_argument("--eval_epochs", type=int, default=100)
    p.add_argument("--train_size", type=int, default=50000)
    p.add_argument("--classes", choices=["0-9", "0-4", "0-99"], default="0-9", help="0-9 / 0-4: CIFAR-10; 0-99: CIFAR-100")
    p.add_argument("--mode", choices=["both", "train", "eval"], default="both",
                   help="train: pretrain and save; eval: load the saved encoder and run linear evaluation")
    p.add_argument("--readout_k", type=int, nargs="+", default=[2], help="k-qubit Pauli representations to evaluate")
    p.add_argument("--eval_device", choices=["auto", "cpu"], default="auto")
    args = p.parse_args()

    os.makedirs("./ablation", exist_ok=True)
    name = f"{args.variant}_{cifar_name(args.classes)}_{args.classes}_32_{args.temperature}_seed{args.seed}"
    path = f"./ablation/encoder_{name}_final.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = int(os.environ.get("NUM_WORKERS", len(os.sched_getaffinity(0))))
    print(f"Variant={args.variant} tau={args.temperature} seed={args.seed} classes={args.classes} "
          f"mode={args.mode} device={device} workers={workers}")
    check_against_pennylane(max(args.readout_k) if args.mode != "train" else 2)

    set_seed(args.seed)  # seed the encoder initialisation too (nqessl_ablation.py seeds only inside pretrain)
    encoder, emb = Encoder().to(device), Embedding(args.variant).to(device)
    if args.mode == "eval":
        encoder.load_state_dict(torch.load(path, map_location=device))
        print(f"Loaded {path}")
    else:
        pretrain(encoder, emb, args, device, workers)
        torch.save(encoder.state_dict(), path)
    if args.mode == "train":
        return

    # ---------------- linear evaluation on k-qubit Pauli features
    eval_device = torch.device("cpu") if args.eval_device == "cpu" else device
    encoder, emb = encoder.to(eval_device), emb.to(eval_device)
    to_tensor = transforms.ToTensor()
    y_train, l_train = encoder_outputs(encoder, class_subset(cifar(args.classes, True, to_tensor), args.classes), eval_device, workers)
    y_test, l_test = encoder_outputs(encoder, class_subset(cifar(args.classes, False, to_tensor), args.classes), eval_device, workers)
    num_classes = {"0-9": 10, "0-4": 5, "0-99": 100}[args.classes]
    for k in args.readout_k:
        start = time.time()
        feats = lambda y: torch.cat([emb.pauli_features(y[i:i + 2048].to(eval_device), k).cpu() for i in range(0, len(y), 2048)])
        feat_train, feat_test = TensorDataset(feats(y_train), l_train), TensorDataset(feats(y_test), l_test)
        best_acc, best_epoch = linear_eval(feat_train, feat_test, num_classes, args.eval_epochs, eval_device)
        print(f"k={k} ({feat_train.tensors[0].shape[1]} features): best epoch {best_epoch}, "
              f"best accuracy {best_acc:.2f}%, {(time.time() - start) / 60:.1f} min")
        print(f"ABLATION_RESULT variant={args.variant} tau={args.temperature} seed={args.seed} "
              f"classes={args.classes} k={k} acc={best_acc:.2f}")


def pretrain(encoder, emb, args, device, workers):
    set_seed(args.seed)
    optimizer = optim.Adam(encoder.parameters(), lr=1e-3, weight_decay=1e-6)
    train = cifar(args.classes, True, TwoCropsTransform(AUG_STL if args.classes == "stl10" else AUG), pretrain=True)
    train = class_subset(train, args.classes)
    train = torch.utils.data.Subset(train, range(min(args.train_size, len(train))))
    # persistent_workers=False: workers are re-seeded from the torch RNG every epoch, so a resumed run is exact
    loader = DataLoader(train, batch_size=32, shuffle=True, num_workers=workers,
                        pin_memory=True, persistent_workers=False)
    state_path = os.path.join(args.ckpt_dir, "state_last.pth") if args.ckpt_dir else None
    if state_path:
        os.makedirs(args.ckpt_dir, exist_ok=True)
    start_epoch = 1
    if args.resume and state_path and os.path.exists(state_path):
        start_epoch = load_state(state_path, encoder, optimizer)
    start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()
        encoder.train()
        total = 0
        for (v1, v2), _ in loader:
            loss = ntxent_fidelity(emb, encoder(v1.to(device)), encoder(v2.to(device)), args.temperature)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"Epoch [{epoch}/{args.epochs}], Average Loss: {total / len(loader):.4f}, "
              f"Time: {time.time() - epoch_start:.2f}s, Elapsed: {(time.time() - start) / 60:.1f} min", flush=True)
        if state_path:
            # Checkpoint every 5 epochs up to 400, then every 100
            if checkpoint_due(epoch):
                torch.save(encoder.state_dict(), os.path.join(args.ckpt_dir, f"ep{epoch}.pth"))
            save_state(state_path, encoder, optimizer, epoch)


if __name__ == "__main__":
    main()
