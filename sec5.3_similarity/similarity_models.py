"""
Encoders of Figures 4 and 6 (d = 8, CIFAR-10 0-9; ResNet-18 or the lightweight CNN) and the similarity each was trained
with, identical to the training code (hz_classical.Encoder, simclr_train.Encoder, nqessl_fast.Embedding, kernel_ssl.ZZDepth).

  encoder           output y (batch, 8)
  SimCLR w/o ph     SimCLREncoder: trunk (ResNet-18 without its fc, or the lightweight CNN) -> Linear(., 8), raw output
  HZ, ZZ l=1,2,3    QEncoder: same trunk -> Linear(., 8) -> pi * sigmoid  (angles in (0, pi))

  similarity (the one each model was trained with)
  SimCLR            cosine(y, y')
  HZ                |<psi(y)|psi(y')>|^2, |psi(y)> = exp(i phi(y)) / 16,  phi_z = sum_a y_a Z_a(z) / 2
  ZZ l=1            same with phi_z += sum_{ring (a, a+1 mod 8)} (pi - y_a)(pi - y_b) Z_a(z) Z_b(z) / 2
  ZZ l=2,3          |psi> = [D(y) H^{(x)8}]^l |0>, D(y) = diag(exp(i phi_ZZ(y)))  (l = 1 gives the ZZ l=1 state)
  Z_a(z) = 1 - 2 bit_a(z), wire 0 = most significant bit of the basis index z (PennyLane convention).

Usage:
  from similarity_models import load
  enc, sim = load("zz2", "resnet18", CKPT)   # enc: nn.Module (eval mode), sim(y1, y2) -> (n1, n2) similarity matrix
"""
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

from simple_encoder import SIMPLE_CNN_OUT, simple_cnn_features

N = 8
RING = [(k, k + 1) for k in range(N - 1)] + [(N - 1, 0)]

# training augmentation (CIFAR-10, 32 x 32); the figure uses two views of each test image drawn with this
AUG = transforms.Compose([
    transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),
    transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
    transforms.RandomGrayscale(p=0.2),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
])


def trunk(arch):
    """(feature extractor, its output width)"""
    if arch == "simplecnn":
        return simple_cnn_features(), SIMPLE_CNN_OUT
    return nn.Sequential(*list(models.resnet18(weights=None).children())[:-1]), 512


class QEncoder(nn.Module):
    """HZ / ZZ encoder: angles y = pi * sigmoid(fc(features))."""

    def __init__(self, arch, dim=8):
        super().__init__()
        self.features, width = trunk(arch)
        self.fc = nn.Linear(width, dim, bias=True)

    def forward(self, x):
        return torch.sigmoid(self.fc(self.features(x).flatten(1))) * np.pi


class SimCLREncoder(nn.Module):
    """SimCLR encoder: raw fc output (the checkpoint also holds an unused projection_head.* entry when trained with one;
    this w/o-ph checkpoint is loaded with those keys ignored)."""

    def __init__(self, arch, dim=8):
        super().__init__()
        self.features, width = trunk(arch)
        self.fc = nn.Linear(width, dim, bias=True)

    def forward(self, x):
        return self.fc(self.features(x).flatten(1))


def _Z(device):
    idx = torch.arange(2 ** N, device=device)
    bits = ((idx.unsqueeze(1) >> (N - 1 - torch.arange(N, device=device))) & 1).double()
    return 1 - 2 * bits                                           # (256, 8)


def phases(y, zz):
    y = y.double()
    Z = _Z(y.device)
    phase = y @ Z.T / 2
    if zz:
        for a, b in RING:
            phase = phase + ((np.pi - y[:, a]) * (np.pi - y[:, b])).unsqueeze(1) * (Z[:, a] * Z[:, b]).unsqueeze(0) / 2
    return phase


def _hadamard(device):
    h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64) / np.sqrt(2)
    H = h
    for _ in range(N - 1):
        H = torch.kron(H, h)
    return H.to(torch.complex128).to(device)


def states(y, model):
    """256-amplitude state of each row of y; model in hz, zz1, zz2, zz3."""
    d = torch.exp(1j * phases(y, zz=model != "hz"))
    psi = d / np.sqrt(2 ** N)
    if model in ("zz2", "zz3"):
        H = _hadamard(y.device)
        for _ in range(int(model[-1]) - 1):
            psi = d * (psi @ H)
    return psi


def similarity(model):
    if model == "simclr_noph":
        def cos(y1, y2):
            return torch.nn.functional.normalize(y1.double(), dim=1) @ torch.nn.functional.normalize(y2.double(), dim=1).T
        return cos

    def fid(y1, y2):
        return (states(y1, model).conj() @ states(y2, model).T).abs() ** 2
    return fid


def load(model, arch, path, device="cpu"):
    """model in simclr_noph, hz, zz1, zz2, zz3; arch in resnet18, simplecnn -> (encoder in eval mode, similarity function)."""
    state = torch.load(path, map_location=device)
    if model == "simclr_noph":
        enc = SimCLREncoder(arch)
        state = {k: v for k, v in state.items() if not k.startswith("projection_head")}
    else:
        enc = QEncoder(arch)
    enc.load_state_dict(state)          # strict: every trunk / fc key must match
    return enc.to(device).eval(), similarity(model)
