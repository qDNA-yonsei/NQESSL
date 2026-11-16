"""pauli3 readout (1-, 2- and 3-qubit Pauli expectations, same features and order as the dense state-vector readout) of the
ring embeddings of zz_ring.py without the 2^n state vector and without materialising the features (2026-11-02).

Light cone (zz_ring.py): U^+ P_a U is supported on a - l .. a + l, so expectations factorise across ring gaps > 2l. Only three
kinds of values are not products: <P_i>, <P_i Q_{i+d}> with d <= 2l and <P_i Q_{i+d1} R_{i+d1+d2}> with d1, d2 <= 2l. Each is
computed on the open-chain window from its first qubit - l to its last qubit + l (at most 6l + 1 qubits, needs n >= 6l + 1).
compact() returns these values, 3n + 9 (2l) n + 27 (2l)^2 n per sample; RingPauli3Linear rebuilds the 3n + 9 C(n,2) + 27 C(n,3)
features of a batch from them on the GPU: each feature is the product of at most three compact values (index table).
"""
from itertools import combinations

import numpy as np
import torch
import torch.nn as nn

import nqessl_fast as nf
from zz_ring import ring_angles


def wht(psi, L):
    """H^{(x)L} on the last dimension (2^L) of a tensor it may overwrite; zz_ring.fwht without the copies."""
    shp = psi.shape
    for q in range(L):
        v = psi.view(*shp[:-1], 2 ** q, 2, 2 ** (L - q - 1))
        a, b = v[..., 0, :], v[..., 1, :]
        a.add_(b); b.mul_(-2).add_(a)
    return psi.div_(2 ** (L / 2))


def sizes(n, l):
    return 3 * n, 9 * 2 * l * n, 27 * (2 * l) ** 2 * n


def compact(emb, y, cdtype=torch.complex64):
    """emb: zz_ring.ZZRing. y (B, n or 2n) -> (B, C) float32, layout: singles (i, P), pairs (d, i, PQ), triples (d1, d2, i, PQR)."""
    n, l = emb.n, emb.l
    assert n >= 6 * l + 1, f"pauli3 light-cone readout needs n >= {6 * l + 1}"
    dev = y.device
    t, c = ring_angles(y.double())
    B = y.shape[0]
    P = {m: nf.pauli_strings(m, dev).to(cdtype) for m in (1, 2, 3)}
    SITE = torch.tensor([[1., -1.], [1., -1.]], dtype=torch.float64, device=dev)   # z_k
    BOND = torch.tensor([[1., -1.], [-1., 1.]], dtype=torch.float64, device=dev)   # z_{k-1} z_k

    def windows(w):
        """States of the open chains i - l .. i + w + l for every i: (B, n, 2^L), L = w + 2l + 1."""
        L = w + 2 * l + 1
        idx = (torch.arange(n, device=dev).unsqueeze(1) - l + torch.arange(L, device=dev)) % n
        tw, cw = t[:, idx], c[:, idx]
        d = torch.stack([torch.exp(0.5j * tw[..., 0]), torch.exp(-0.5j * tw[..., 0])], -1).to(cdtype)      # (B, n, 2)
        for k in range(1, L):                                                   # append qubit k: factors [z_{k-1}, z_k], fp64 only per site
            e, g = tw[..., k].unsqueeze(-1).unsqueeze(-1), cw[..., k - 1].unsqueeze(-1).unsqueeze(-1)
            f = torch.exp(0.5j * (e * SITE + g * BOND)).to(cdtype)              # (B, n, 2, 2)
            d = (d.view(B, n, -1, 2, 1) * f.unsqueeze(2)).flatten(2)
        psi = d / 2 ** (L / 2)
        for _ in range(l - 1):
            psi = d * wht(psi, L)
        return psi.view(B, n, *([2] * L))

    def expect(psi, offs):
        """Expectations of all Pauli strings on the window positions l + offs: (B, n * 3^m)."""
        m = len(offs)
        src = tuple(l + o + 2 for o in offs)
        v = psi.movedim(src, tuple(range(2, m + 2))).reshape(B, n, 2 ** m, -1)
        rho = v @ v.conj().transpose(-1, -2)
        return torch.einsum("bnij,pji->bnp", rho, P[m]).real.reshape(B, -1).float()

    one = expect(windows(0), (0,))
    pair, tri = [None] * (2 * l), [[None] * (2 * l) for _ in range(2 * l)]
    for w in range(1, 4 * l + 1):                                               # all values of a given width share one window state
        psi = windows(w)
        if w <= 2 * l:
            pair[w - 1] = expect(psi, (0, w))
        for d1 in range(max(1, w - 2 * l), min(w - 1, 2 * l) + 1):
            tri[d1 - 1][w - d1 - 1] = expect(psi, (0, d1, w))
        del psi
    return torch.cat([one] + pair + [x for row in tri for x in row], 1)


def feature_index(n, l):
    """(F, 3) compact indices of each feature, in the order of the dense state-vector readout; the value C means 1."""
    n1, n2, n3 = sizes(n, l)
    C = n1 + n2 + n3
    s = lambda a, Pa: 3 * a + Pa
    def p(i, d, Pi, Pj):                                                        # <P_i Q_{i+d}>
        return n1 + 9 * ((d - 1) * n + i) + 3 * Pi + Pj
    def tr(i, d1, d2, Pi, Pj, Pk):                                              # <P_i Q_{i+d1} R_{i+d1+d2}>
        return n1 + n2 + 27 * (((d1 - 1) * 2 * l + d2 - 1) * n + i) + 9 * Pi + 3 * Pj + Pk
    def near(a, b, Pa, Pb):                                                     # ring order: a -> b within 2l?
        d = (b - a) % n
        if d <= 2 * l:
            return p(a, d, Pa, Pb)
        return p(b, n - d, Pb, Pa) if n - d <= 2 * l else None
    rows = [(s(a, P_), C, C) for a in range(n) for P_ in range(3)]
    for a, b in combinations(range(n), 2):
        for Pa in range(3):
            for Pb in range(3):
                x = near(a, b, Pa, Pb)
                rows.append((x, C, C) if x is not None else (s(a, Pa), s(b, Pb), C))
    for a, b, c in combinations(range(n), 3):
        q = (a, b, c)
        arcs = [b - a, c - b, n - (c - a)]
        start = next((r for r in range(3) if arcs[r] <= 2 * l and arcs[(r + 1) % 3] <= 2 * l), None)   # connected chain from q[r]
        for Pa in range(3):
            for Pb in range(3):
                for Pc in range(3):
                    Ps = (Pa, Pb, Pc)
                    if start is not None:
                        r0, r1, r2 = start, (start + 1) % 3, (start + 2) % 3
                        rows.append((tr(q[r0], arcs[r0], arcs[r1], Ps[r0], Ps[r1], Ps[r2]), C, C))
                        continue
                    x = near(a, b, Pa, Pb)                                      # at most one near pair (else connected)
                    if x is not None:
                        rows.append((x, s(c, Pc), C)); continue
                    x = near(b, c, Pb, Pc)
                    if x is not None:
                        rows.append((x, s(a, Pa), C)); continue
                    x = near(a, c, Pa, Pc)
                    rows.append((x, s(b, Pb), C) if x is not None else (s(a, Pa), s(b, Pb), s(c, Pc)))
    return torch.from_numpy(np.asarray(rows, dtype=np.int32))


def materialise(x, index):
    x = torch.cat([x, torch.ones(x.shape[0], 1, device=x.device, dtype=x.dtype)], 1)
    return x[:, index[:, 0]] * x[:, index[:, 1]] * x[:, index[:, 2]]


class RingPauli3Linear(nn.Module):
    """nn.Linear over all pauli3 features; input: compact values. Same initialisation and parameters as the explicit probe."""

    def __init__(self, n, l, num_classes):
        super().__init__()
        index = feature_index(n, l).long()
        self.register_buffer("index", index)
        self.linear = nn.Linear(index.shape[0], num_classes)

    def forward(self, x):
        if not self.training and x.shape[0] > 256:                              # accuracy() passes 4096 images: 19 GB of features per factor at n = 64
            return torch.cat([self(x[i:i + 256]) for i in range(0, x.shape[0], 256)])
        with torch.no_grad():
            f = materialise(x, self.index)
        return self.linear(f)
