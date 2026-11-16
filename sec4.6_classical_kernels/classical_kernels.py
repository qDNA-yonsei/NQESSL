"""
classical_kernels.py: classical-kernel baselines (Section 4.6, Appendix F) with ResNet-18 -> Linear(512, d) (--encoder resnet18) or
the lightweight CNN -> Linear(64, d) (--encoder simplecnn).
Pretraining: encoder -> sigmoid * pi (suffix _nosig: the raw output) -> classical kernel as the NT-Xent similarity,
Adam 1e-3, wd 1e-6, batch 32, 100 epochs, two views encoded separately. Kernels (ClassicalKernel), all with k(y, y) = 1:
  rbf_g<gamma>   exact Gaussian kernel exp(-gamma |y - y'|^2)
  rff_g<gamma>   cosine of 2 d^2 fixed random Fourier features, w ~ N(0, 2 gamma I), b ~ U[0, 2 pi], drawn with the run seed
  poly_p<p>      normalised inhomogeneous polynomial kernel of u = (y - pi/2) / sqrt(d)
Linear evaluation: RBF / RFF on the 2 d^2 unnormalised random Fourier features, Poly-p on its exact feature map
(C(d + p, p) features); 90/10 stratified split of the labelled training set (seed 0), Adam 1e-3, batch 256, 100 epochs.

Usage: python3 -u classical_kernels.py --mode train --ckpt_dir ckpt/tables6_7/0-9/resnet18_rbf_g0.25_d16_t0.1/seed0 --encoder resnet18 --dataset c10_09 --method rbf_g0.25 --dim 16 --temperature 0.1 --seed 0
       python3 -u classical_kernels.py --mode eval --ckpt ckpt/tables6_7/0-9/resnet18_rbf_g0.25_d16_t0.1/seed0/ep100.pth --encoder resnet18 --dataset c10_09 --method rbf_g0.25 --dim 16 --temperature 0.1 --seed 0
Train and eval steps: common/train_eval_io.py.
"""
import argparse
import os
import random
import time
from itertools import combinations, combinations_with_replacement
from math import factorial, prod

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

import train_eval_io as tio

DATASETS = {  # name: (torchvision dataset, classes)
    "c10_04": ("CIFAR10", range(0, 5)),
    "c10_59": ("CIFAR10", range(5, 10)),
    "c10_09": ("CIFAR10", range(0, 10)),
    "c100": ("CIFAR100", range(0, 100)),
    "stl10": ("STL10", range(0, 10)),
}


class ClassicalKernel(nn.Module):
    """Classical similarities on the angles y in [0, pi]^d, all with k(y, y) = 1 like the fidelity, and a readout of
    D = 2 d^2 random features of the same kernel (inner products approximate k; same size as HZ's Pauli readout).
      rbf_g<gamma>: exp(-gamma ||y - y'||^2); readout: random Fourier features sqrt(2) cos(W y + b), W ~ N(0, 2 gamma)
      rff_g<gamma>: cosine similarity of those random Fourier features (fixed W, b); readout: the same features
      poly_p<p>   : normalised (u.u' + 1)^p with u = (y - pi/2) / sqrt(d); readout: its exact feature map, the
                    degree-p monomials of x = [u, 1] times sqrt(multinomial coefficient), / |x|^p -> C(d + p, p)
                    features, whose inner products equal the kernel
    W, b depend only on (method, d, seed), so they are rebuilt identically when an encoder is reloaded."""

    def __init__(self, method, d, seed):
        super().__init__()
        self.kind, p = method.split("_")
        self.param = float(p[1:])
        D = 2 * d * d
        g = torch.Generator().manual_seed(seed)
        if self.kind == "poly":
            self.p = int(self.param)
            monos = list(combinations_with_replacement(range(d + 1), self.p))
            self.register_buffer("idx", torch.tensor(monos, dtype=torch.long))
            self.register_buffer("w", torch.tensor(
                [(factorial(self.p) / prod(factorial(m.count(k)) for k in set(m))) ** 0.5 for m in monos],
                dtype=torch.float64))
        else:
            self.register_buffer("W", torch.randn(d, D, generator=g, dtype=torch.float64) * (2 * self.param) ** 0.5)
            self.register_buffer("b", torch.rand(D, generator=g, dtype=torch.float64) * 2 * np.pi)

    def _u(self, y):
        u = (y.double() - np.pi / 2) / y.shape[1] ** 0.5
        return torch.cat([u, torch.ones_like(u[:, :1])], 1)

    def _features(self, y):
        if self.kind == "poly":
            x = self._u(y)
            return x[:, self.idx].prod(-1) * self.w / x.norm(dim=1, keepdim=True) ** self.p
        return 2 ** 0.5 * torch.cos(y.double() @ self.W + self.b)

    def kernel(self, y1, y2):
        if self.kind == "rbf":
            y1, y2 = y1.double(), y2.double()
            d2 = (y1.pow(2).sum(1, keepdim=True) + y2.pow(2).sum(1) - 2 * y1 @ y2.T).clamp_min(0)
            return torch.exp(-self.param * d2)
        if self.kind == "rff":
            f1, f2 = nn.functional.normalize(self._features(y1), dim=1), nn.functional.normalize(self._features(y2), dim=1)
            return f1 @ f2.T
        u1, u2 = self._u(y1), self._u(y2)
        n1, n2 = u1.pow(2).sum(1), u2.pow(2).sum(1)
        return (u1 @ u2.T) ** self.p / (n1[:, None] * n2[None, :]) ** (self.p / 2)

    def readout(self, y):
        return self._features(y).float()


# ---------------------------------------------------------------- model / data
def resnet18_features():
    """ResNet-18 without its fc layer (512-dim output)."""
    return nn.Sequential(*list(models.resnet18(weights=None).children())[:-1])


def simple_cnn_features():
    """The lightweight CNN: three conv-BN-ReLU-maxpool blocks (16, 32, 64 channels), global average pooling (64-dim output)."""
    layers, c_in = [], 3
    for c_out in (16, 32, 64):
        layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        c_in = c_out
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))


ENCODERS = {"resnet18": (resnet18_features, 512), "simplecnn": (simple_cnn_features, 64)}


class Encoder(nn.Module):
    def __init__(self, d, sigmoid, encoder="resnet18"):
        super().__init__()
        make, width = ENCODERS[encoder]
        self.features = make()
        self.fc = nn.Linear(width, d, bias=True)
        self.sigmoid = sigmoid
        for m in self.modules():  # Kaiming-normal convolutions, BatchNorm weight 1 / bias 0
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
    if kind == "STL10":  # pretraining on the 100k unlabeled images (96 x 96)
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
    return emb.kernel(z, z)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pretrain(encoder, emb, args, device, workers, state_path):
    optimizer = optim.Adam(encoder.parameters(), lr=1e-3, weight_decay=1e-6)
    train, _ = load(args.dataset, "pretrain", TwoCropsTransform(augmentation(96 if args.dataset == "stl10" else 32)))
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
def features(encoder, name, split, device, workers):
    """Encoder outputs y and labels; the kernel's readout features are computed from y in main."""
    encoder.eval()
    ds, offset = load(name, split, transforms.ToTensor())
    fs, labels = [], []
    for img, label in DataLoader(ds, batch_size=512, shuffle=False, num_workers=workers):
        y = encoder(img.to(device))
        fs.append(y.float())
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


def linear_eval(tr, val, te, num_classes, epochs, device, fmap=None, chunk=4096):
    """Train on tr; return (best validation accuracy, test accuracy at that epoch, that epoch,
    best test accuracy over all epochs, its epoch). fmap: per-batch feature map applied to the stored inputs."""
    f = fmap if fmap is not None else (lambda x: x)
    set_seed(0)
    clf = nn.Linear(f(tr[0][:1]).shape[1], num_classes).to(device)
    opt = optim.Adam(clf.parameters(), lr=1e-3, weight_decay=1e-6)
    acc = lambda d: 100 * sum((clf(f(d[0][i:i + chunk])).argmax(1) == d[1][i:i + chunk]).sum().item()
                              for i in range(0, len(d[1]), chunk)) / len(d[1])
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
    p.add_argument("--encoder", choices=list(ENCODERS), required=True)
    p.add_argument("--dataset", choices=list(DATASETS), required=True)
    p.add_argument("--method", required=True, help="rbf_g<gamma>, rff_g<gamma>, poly_p<degree>, optional suffix _nosig")
    p.add_argument("--dim", type=int, required=True)
    p.add_argument("--temperature", required=True, help="kept as given so that names match the run list")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--eval_epochs", type=int, default=100)
    p.add_argument("--train_size", type=int, default=0, help="smoke tests only: use the first images")
    tio.add_args(p)
    args = p.parse_args()
    tio.check_args(args)
    name = f"{args.encoder}_{args.dataset}_{args.method}_d{args.dim}_tau{args.temperature}_seed{args.seed}"
    tau = args.temperature
    args.temperature = float(tau)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = int(os.environ.get("NUM_WORKERS", len(os.sched_getaffinity(0))))
    torch.backends.cudnn.benchmark = True
    print(f"{name} ({args.mode}): device={device} workers={workers}")

    assert args.method.startswith(("rbf_g", "rff_g", "poly_p")), f"unknown method {args.method}"
    nosig = args.method.endswith("_nosig")  # kernel on the raw (unbounded) encoder output
    kernel_name = args.method.removesuffix("_nosig")
    set_seed(args.seed)
    encoder = Encoder(args.dim, sigmoid=not nosig, encoder=args.encoder).to(device)
    emb = ClassicalKernel(kernel_name, args.dim, args.seed).to(device)
    assert all(k.startswith(("features.", "fc.")) for k in encoder.state_dict()), "unexpected modules in the encoder"
    print(f"Encoder: {args.encoder} -> Linear({ENCODERS[args.encoder][1]}, {args.dim})" + f"{'' if nosig else ' -> sigmoid*pi'} -> classical kernel {kernel_name}")

    if args.mode == "train":
        final, state_path = tio.train_paths(args)
        if final:
            pretrain(encoder, emb, args, device, workers, state_path)
            tio.finish_training(encoder, args, final, state_path, __file__)
        return
    tio.load_encoder(encoder, args, device)

    f_train, l_train = features(encoder, args.dataset, "train", device, workers)
    f_test, l_test = features(encoder, args.dataset, "test", device, workers)
    tr, va = validation_split(l_train)
    tr, va = tr.to(device), va.to(device)
    f_tr, f_va = f_train[tr], f_train[va]
    del f_train
    f_tr, f_va, f_test = [torch.cat([emb.readout(a) for a in x.split(4096)]) for x in (f_tr, f_va, f_test)]
    print(f"Linear evaluation: {f_tr.shape[1]} features, "
          f"train {tr.sum().item()}, validation {va.sum().item()}, test {len(l_test)}")
    r = linear_eval(
        (f_tr, l_train[tr]), (f_va, l_train[va]), (f_test, l_test), len(DATASETS[args.dataset][1]), args.eval_epochs,
        device)
    tio.report(name, args, r, f"{args.dataset} {args.method} {args.dim} {tau} {args.seed} {r[0]:.2f} {r[1]:.2f} {r[2]} {r[3]:.2f} {r[4]}")


if __name__ == "__main__":
    main()
