"""Exact batched state-vector simulation (torch, complex128) of the original QSSL quantum representation layer, as a
drop-in replacement for the PennyLane TorchLayer in qssl_train.py (qnn = True), which simulates one sample at a time.
Circuit (Unitary.AngleEmbedding + Unitary.QNN, 8 qubits, wire 0 = most significant):
  RX(x_i) on every qubit; RY(w_i); CRX(w_{8+i}) on (i, i+1) for i = 0..6 and (7, 0); RY(w_{16+i}); CRX(w_{24+i}) ring;
  output <Z_i> for i = 0..7.
The trainable parameter is called `weights` (32 values, initialised uniformly in [0, 2*pi) like TorchLayer), so the
state_dict key `qrl.weights` matches checkpoints written with the PennyLane layer.
tests/check_qssl_fast_qnn.py compares values and gradients with PennyLane."""
import math

import torch
import torch.nn as nn

N = 8


def _apply_1q(psi, U, q):
    """psi: (B, 2, ..., 2); U: (2, 2) or (B, 2, 2); apply U to qubit q."""
    psi = psi.movedim(q + 1, -1)                                       # (B, ..., 2)
    if U.dim() == 2:
        psi = psi @ U.transpose(0, 1)
    else:
        shape = psi.shape
        psi = torch.einsum("bij,bkj->bki", U, psi.reshape(shape[0], -1, 2)).reshape(shape)
    return psi.movedim(-1, q + 1)


def _apply_controlled(psi, U, c, t):
    """Apply U to target t where control c is |1>."""
    p0, p1 = psi.select(c + 1, 0), psi.select(c + 1, 1)              # each (B, 2, ..., 2) with N-1 qubit axes
    tt = t if t < c else t - 1
    p1 = _apply_1q(p1, U, tt)
    return torch.stack([p0, p1], dim=c + 1)


def _rx(a):
    c, s = torch.cos(a / 2), torch.sin(a / 2)
    return torch.stack([torch.stack([c + 0j, -1j * s], -1), torch.stack([-1j * s, c + 0j], -1)], -2)


def _ry(a):
    c, s = torch.cos(a / 2), torch.sin(a / 2)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(torch.complex128)


def qssl_z(x, w):
    """x: (B, 8) angles, w: (32,) weights -> (B, 8) <Z_i>, float64."""
    x, w = x.double(), w.double()
    c, s = torch.cos(x / 2), torch.sin(x / 2)
    qubits = torch.stack([c + 0j, -1j * s], -1)                        # RX(x)|0> per qubit: (B, 8, 2)
    psi = qubits[:, 0]
    for i in range(1, N):
        psi = (psi.unsqueeze(-1) * qubits[:, i].reshape(-1, *([1] * i), 2))
    for layer in (0, 16):
        for i in range(N):
            psi = _apply_1q(psi, _ry(w[layer + i]), i)
        for i in range(N):
            psi = _apply_controlled(psi, _rx(w[layer + 8 + i]), i, (i + 1) % N)
    prob = psi.abs() ** 2
    out = []
    for i in range(N):
        p = prob.movedim(i + 1, 1).reshape(prob.shape[0], 2, -1).sum(-1)
        out.append(p[:, 0] - p[:, 1])
    return torch.stack(out, 1)


class FastQRL(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.rand(4 * N) * 2 * math.pi)

    def forward(self, x):
        return qssl_z(x, self.weights).to(x.dtype)
