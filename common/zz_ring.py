"""Ring ZZ embedding of depth l on n = d qubits without the 2^n state vector (for d = 32, 64, ...).

|y> = [D(y) H^{(x)n}]^l |0>,  D(y) = exp(i sum_a y_a Z_a / 2 + i sum_a c_a Z_a Z_{a+1} / 2),  c_a = (pi - y_a)(pi - y_{a+1}),
ring pairs (a, a+1 mod n) - the same state as kernel_ssl.ZZDepth(l) (n = 8) and its n-qubit generalisation.

1) Fidelity |<y|y'>|^2 (training kernel), exact, by a ring transfer matrix.
   <y|y'> = <+| D_y^+ H ... H D_y^+ D_y' H ... H D_y' |+> has 2l - 1 diagonal layers; inserting computational bases between
   them, each qubit a carries 2l - 1 bits sigma_a, the H's give a site weight (-1)^{x_k x_{k+1}} / 2 per H (and 2^{-n/2}
   from each |+>), the Z phases a site weight and the ring-ZZ phases a bond matrix B_a between qubits a and a + 1 that is a
   Kronecker product of 2 x 2 matrices. So <y|y'> = Tr prod_a diag(w_a) B_a, a product of n (2^{2l-1})^2 matrices
   (32 x 32 for l = 3), evaluated for all pairs of a batch.
2) pauli2 readout (1- and 2-qubit Pauli expectations, same features and order as nqessl_fast.Embedding.pauli_features),
   exact, by the light cone: U^+ P_a U is supported on qubits a - l .. a + l, so for qubits at ring distance > 2l
   <P_a P_b> = <P_a><P_b> (product state |+>), and every other expectation equals the one of the open-chain circuit on the
   window a - l .. a + 3l (all gates inside the window; the omitted gates are outside the past light cone), simulated
   densely (2^{4l+1} amplitudes, 8192 for l = 3). Needs n >= 4l + 1 (window without wrap-around).
"""
from itertools import combinations

import numpy as np
import torch
import torch.nn as nn

import nqessl_fast as nf


def ring_angles(y):
    """Z angles y (B, n) and ring-ZZ angles c_a = (pi - y_a)(pi - y_{a+1}) (B, n)."""
    y = y.double()
    return y, (np.pi - y) * (np.pi - y.roll(-1, dims=1))


class ZZRing(nn.Module):
    def __init__(self, n, layers=3, fast=True):
        super().__init__()
        self.n, self.l = n, layers
        self.cdtype = torch.complex64 if fast else torch.complex128   # transfer-matrix product (fp64 is slow on A6000)
        K = 2 * layers - 1                                                      # diagonal layers in <y|y'>
        bits = ((torch.arange(2 ** K).unsqueeze(1) >> (K - 1 - torch.arange(K))) & 1)      # (2^K, K), layer k = bit k
        z = (1 - 2 * bits).double()
        sign = torch.ones(2 ** K, dtype=torch.float64)
        for k in range(K - 1):
            sign = sign * (1 - 2 * (bits[:, k] & bits[:, k + 1])).double()     # (-1)^{x_k x_{k+1}} of the H between them
        self.register_buffer("z", z)                                            # (2^K, K)
        self.register_buffer("site_sign", sign / 2 ** ((K + 1) / 2))            # 2^{-1/2} per qubit from each of K-1 H's, 2 |+>
        self.register_buffer("zz", z.unsqueeze(1) * z.unsqueeze(0))             # (2^K, 2^K, K): z_k(a) z_k(a+1)

    # ------------------------------------------------------------------ fidelity
    def _overlap(self, y1, y2):
        """<y1|y2> for matched rows y1, y2 (P, n) -> (P,) complex."""
        l = self.l
        t1, c1 = ring_angles(y1)
        t2, c2 = ring_angles(y2)
        # layers k = 0 .. K-1 from the ket side: l - 1 layers D_y2, then D_y1^+ D_y2, then l - 1 layers D_y1^+
        th = torch.stack([t2] * (l - 1) + [t2 - t1] + [-t1] * (l - 1), -1)      # (P, n, K)
        ga = torch.stack([c2] * (l - 1) + [c2 - c1] + [-c1] * (l - 1), -1)
        w = (self.site_sign * torch.exp(0.5j * (th @ self.z.T))).to(self.cdtype)   # (P, n, 2^K) site weights
        e = torch.exp(0.5j * ga).to(self.cdtype)                                # bond matrix B_a = (x)_k [[e, e*], [e*, e]]
        b = torch.stack([torch.stack([e, e.conj()], -1), torch.stack([e.conj(), e], -1)], -2)    # (P, n, K, 2, 2)
        B = b[:, :, 0]
        for k in range(1, b.shape[2]):                                          # layer 0 = most significant bit
            B = (B.unsqueeze(-1).unsqueeze(-3) * b[:, :, k].unsqueeze(-2).unsqueeze(-4)).flatten(-4, -3).flatten(-2, -1)
        M = w.unsqueeze(-1) * B                                                 # diag(w_a) B_a, (P, n, 2^K, 2^K)
        while M.shape[1] > 1:                                                   # ordered product M_0 M_1 ... M_{n-1}
            odd = M[:, -1:] if M.shape[1] % 2 else None
            M = M[:, 0:M.shape[1] - 1:2] @ M[:, 1::2] if odd is not None else M[:, 0::2] @ M[:, 1::2]
            if odd is not None:
                M = torch.cat([M, odd], 1)
        return M[:, 0].diagonal(dim1=-2, dim2=-1).sum(-1).to(torch.complex128)

    def fidelity(self, y1, y2):
        """|<y1_i|y2_j>|^2, (P1, P2); for y1 is y2 only the pairs i <= j are computed (symmetric)."""
        P1, P2 = y1.shape[0], y2.shape[0]
        if y1 is y2:
            i, j = torch.triu_indices(P1, P1, device=y1.device)
            f = self._overlap(y1[i], y1[j]).abs() ** 2
            out = torch.zeros(P1, P1, dtype=f.dtype, device=y1.device)
            out = out.index_put((i, j), f).index_put((j, i), f)
            return out
        i, j = torch.meshgrid(torch.arange(P1, device=y1.device), torch.arange(P2, device=y1.device), indexing="ij")
        return (self._overlap(y1[i.flatten()], y2[j.flatten()]).abs() ** 2).view(P1, P2)

    # ------------------------------------------------------------------ pauli2 readout
    def _window_states(self, y):
        """States of the open-chain windows starting at qubit i - l, length L = 4l + 1, for every i: (B, n, 2^L)."""
        n, l = self.n, self.l
        L = 4 * l + 1
        assert n >= L, f"light-cone readout needs n >= {L}"
        idx = (torch.arange(n, device=y.device).unsqueeze(1) - l + torch.arange(L, device=y.device)) % n     # (n, L)
        t, c = ring_angles(y)
        tw, cw = t[:, idx], c[:, idx][..., :-1]                                 # (B, n, L), (B, n, L-1) internal bonds
        bits = ((torch.arange(2 ** L, device=y.device).unsqueeze(1) >> (L - 1 - torch.arange(L, device=y.device))) & 1)
        z = (1 - 2 * bits).double()                                             # (2^L, L), position 0 = MSB
        phase = (tw @ z.T + cw @ (z[:, :-1] * z[:, 1:]).T) / 2                  # (B, n, 2^L)
        d = torch.exp(1j * phase)
        psi = d / 2 ** (L / 2)
        for _ in range(l - 1):
            psi = d * fwht(psi, L)
        return psi

    def pauli_features(self, y, k=2):
        assert k == 2
        n, l = self.n, self.l
        psi = self._window_states(y.double())                                   # (B, n, 2^L)
        B, L = psi.shape[0], 4 * l + 1
        psi = psi.view(B, n, *([2] * L))
        P1, P2 = nf.pauli_strings(1, y.device), nf.pauli_strings(2, y.device)
        # single-qubit expectations: qubit i is position l of window i
        t = psi.movedim(l + 2, 2).reshape(B, n, 2, -1)
        rho = t @ t.conj().transpose(-1, -2)
        one = torch.einsum("bnij,pji->bnp", rho, P1).real                       # (B, n, 3)
        near = {}
        for dlt in range(1, 2 * l + 1):                                         # pairs (i, i + dlt), ring distance <= 2l
            t = psi.movedim((l + 2, l + dlt + 2), (2, 3)).reshape(B, n, 4, -1)
            rho = t @ t.conj().transpose(-1, -2)                                # order (i, i + dlt)
            e = torch.einsum("bnij,pji->bnp", rho, P2).real.view(B, n, 3, 3)
            for i in range(n):
                j = (i + dlt) % n
                near[(i, j) if i < j else (j, i)] = e[:, i] if i < j else e[:, i].transpose(1, 2)
        feats = [one.reshape(B, 3 * n)]
        for a, b in combinations(range(n), 2):
            feats.append(near[(a, b)].reshape(B, 9) if (a, b) in near
                         else (one[:, a].unsqueeze(2) * one[:, b].unsqueeze(1)).reshape(B, 9))
        return torch.cat(feats, 1).float()


def fwht(psi, L):
    """H^{(x)L} on the last dimension (2^L), any leading dims."""
    shp = psi.shape
    for q in range(L):
        v = psi.reshape(*shp[:-1], 2 ** q, 2, 2 ** (L - q - 1))
        psi = torch.stack([v[..., 0, :] + v[..., 1, :], v[..., 0, :] - v[..., 1, :]], -2) / np.sqrt(2)
    return psi.reshape(shp)
