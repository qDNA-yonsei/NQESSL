"""
Lightweight-CNN encoder, data loading and linear probe of the noisy simulation (noisy_ssl.py, eval_cross.py,
kernel_shrink.py): Kaiming-normal convolutions; CIFAR-10 / CIFAR-100 / STL-10 (STL-10 pretraining on the 100k unlabelled
images at 96 x 96, probe on train 5k / test 8k); stratified 90/10 split of the labelled training set (seed 0); linear probe,
Adam 1e-3, wd 1e-6, batch 256, lr x0.1 after epochs 60 and 80, best test accuracy over the probe epochs.
"""
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Subset
from torchvision import datasets, transforms

DATASETS = {  # name: (torchvision dataset, classes)
    "c10_04": ("CIFAR10", range(0, 5)),
    "c10_59": ("CIFAR10", range(5, 10)),
    "c10_09": ("CIFAR10", range(0, 10)),
    "c100": ("CIFAR100", range(0, 100)),
    "stl10": ("STL10", range(0, 10)),
}


# ---------------------------------------------------------------- ZZ embedding, depth L (entangled, exact statevector)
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
    if kind == "STL10":
        stl_split = {"pretrain": "unlabeled", "train": "train", "test": "test"}[split]
        return datasets.STL10("./data", split=stl_split, transform=transform), 0
    ds = getattr(datasets, kind)("./data", train=split != "test", transform=transform)
    if len(classes) < len(ds.classes):
        ds = Subset(ds, [i for i, t in enumerate(ds.targets) if t in classes])
    return ds, classes[0]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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
