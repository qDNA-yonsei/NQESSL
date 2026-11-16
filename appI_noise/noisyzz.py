"""
Noisy ZZ embedding (depth L, n qubits, ring) as an exact density-matrix simulation, finite-shot SWAP-test overlaps and
finite-shot Pauli readout, and two gradient estimators for NT-Xent pretraining.

Gate order (= Unitary.ZZEmbedding_L = t2z.ZZEmbedding), per layer:
    for each qubit k:               H(k), E1(k), RZ(-y_k)(k), E1(k)
    for each ring pair (a, b) = (0,1), ..., (n-2,n-1), (n-1,0):
                                    CNOT(a,b), E2(a,b), RZ(-(pi-y_a)(pi-y_b))(b), E1(b), CNOT(a,b), E2(a,b)
RZ(t) = exp(-i t Z / 2); wire 0 is the most significant bit (PennyLane ordering).

Noise convention (recorded): E_p(rho) = (1-p) rho + p/(4^m-1) sum_{P != I} P rho P on the gate's m qubits, p = total
probability of a non-identity Pauli error. m=1 with p1 after every H and every RZ (including the RZ inside each
CNOT-RZ-CNOT); m=2 with p2 as ONE joint two-qubit channel on (control, target) after every CNOT. Implemented exactly via
sum_{all P} P rho P = 2^m Tr_m(rho) (x) I:  E_p(rho) = (1 - p 4^m/(4^m-1)) rho + p 2^m/(4^m-1) Tr_m(rho) (x) I_m.

Similarity: K_ij = Re Tr(rho_i rho_j) (Hilbert-Schmidt overlap; = |<psi_i|psi_j>|^2 for pure states). Finite shots: ideal
SWAP test on the noisy prepared states, N0 ~ Binomial(S, (1 + K)/2), Khat = 2 N0 / S - 1 (no clipping of Khat; the
probability is clipped to [0, 1] only against roundoff). With swap="ideal", SWAP-test gate errors and detector readout
errors are omitted.

Noisy destructive SWAP test (swap="destructive"): per qubit pair (a_k of rho_i, b_k of rho_j) CNOT(a_k, b_k), E2, H(a_k),
E1, measure both in Z with symmetric bit-flip readout error e; shot value prod_k (-1)^(x_k y_k). In the Heisenberg picture
each pair measures (I + aX XX + aY YY + aZ ZZ)/2 with aX = f1 f2 r, aY = f1 f2 r^2, aZ = f2 r (f1 = 1 - 4 p1/3,
f2 = 1 - 16 p2/15, r = 1 - 2e), so the shot mean is Ktilde_ij = Re Tr(rho_i Lam(rho_j)), Lam = per-qubit Pauli scaling
(X, Y, Z) -> (aX, aY, aZ) (self-adjoint, so Ktilde is symmetric). Shots: Binomial(S, (1 + Ktilde)/2); no mitigation.
Pauli readout features: readout error scales a weight-w Pauli expectation by r^w (basis-change gates noiseless).

Gradient (approach A, surrogate): K_used = K_exact + (K_sampled - K_exact).detach(); forward value = sampled,
  backward = exact noisy-channel Jacobian (autograd through the density-matrix circuit) times dL/dK at the sampled K.
"""
import math
import time
from itertools import combinations, product

import torch

PAULI = torch.tensor([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=torch.complex128)  # X, Y, Z


class NoisyZZ:
    def __init__(self, n=8, layers=3, p1=1e-4, p2=1e-3, cdtype=torch.complex64, device="cpu", swap="ideal",
                 readout_err=0.0):
        self.n, self.layers, self.p1, self.p2 = n, layers, p1, p2
        self.swap, self.readout_err = swap, readout_err
        self.N = 2 ** n
        self.cdtype, self.device = cdtype, torch.device(device)
        self.rdtype = torch.float64 if cdtype == torch.complex128 else torch.float32
        self.ring = [(k, k + 1) for k in range(n - 1)] + [(n - 1, 0)]
        ops, self.angle_src = [], []
        for _ in range(layers):
            for k in range(n):
                ops += [("H", k), ("E1", k), ("RZ", k, len(self.angle_src)), ("E1", k)]
                self.angle_src.append(("s", k))
            for a, b in self.ring:
                ops += [("CX", a, b), ("E2", a, b), ("RZ", b, len(self.angle_src)), ("E1", b), ("CX", a, b), ("E2", a, b)]
                self.angle_src.append(("zz", a, b))
        self.ops, self.G = ops, len(self.angle_src)
        z = torch.arange(self.N)
        self.cx_perm = {(a, b): (z ^ (((z >> (n - 1 - a)) & 1) << (n - 1 - b))).to(self.device) for a, b in self.ring}
        self.eye = {m: torch.eye(2 ** m, dtype=cdtype, device=self.device).reshape((2,) * (2 * m)) for m in (1, 2)}
        P = PAULI.to(cdtype).to(self.device)
        self.P1, self.P2 = P, torch.stack([torch.kron(p, q) for p in P for q in P])
        self.pairs = list(combinations(range(n), 2))
        self.n_features = 3 * n + 9 * len(self.pairs)
        r = 1 - 2 * readout_err
        self.feat_scale = torch.tensor([r] * 3 * n + [r * r] * 9 * len(self.pairs), dtype=self.rdtype, device=self.device)
        f1, f2 = 1 - 4 * p1 / 3, 1 - 16 * p2 / 15
        self.swap_alpha = (f1 * f2 * r, f1 * f2 * r * r, f2 * r) if swap == "destructive" else (1.0, 1.0, 1.0)
        aX, aY, aZ = self.swap_alpha                                           # Lam on one qubit, vec index (row, col)
        self.swap_T = torch.tensor([[(1 + aZ) / 2, 0, 0, (1 - aZ) / 2], [0, (aX + aY) / 2, (aX - aY) / 2, 0],
                                    [0, (aX - aY) / 2, (aX + aY) / 2, 0], [(1 - aZ) / 2, 0, 0, (1 + aZ) / 2]],
                                   dtype=cdtype, device=self.device)

        # Fused superoperators for states() (same channel as the op-by-op run(), checked in bench.py). vec index =
        # (row bits, col bits) row-major; unitary U -> kron(U, conj U); depolarizing -> a I + b |vec I><vec I|.
        # Single-qubit block S_k = E1 RZ(theta_k) E1 H. Pair block (a, b) = E2 CX E1_b RZ_b(theta_ab) E2 CX L, where
        # L carries the single-qubit blocks: S_0 (x) S_1 for pair (0, 1), I (x) S_{k} for pair (k-1, k), none for
        # (n-1, 0). Valid because S_k commutes with every earlier pair (none of them touches qubit k).
        c, dv = cdtype, self.device

        def sup(U):
            return torch.kron(U, U.conj())

        def dep(m, p):
            d = 2 ** m
            vI = torch.eye(d, dtype=c).reshape(-1)
            return (1 - p * 4 ** m / (4 ** m - 1)) * torch.eye(d * d, dtype=c) + p * 2 ** m / (4 ** m - 1) * torch.outer(vI, vI)

        def lift(A, Bm):                                                       # A on qubit a, Bm on qubit b
            return torch.einsum("...acmn,...bdop->...abcdmonp", A.reshape(*A.shape[:-2], 2, 2, 2, 2),
                                Bm.reshape(*Bm.shape[:-2], 2, 2, 2, 2)).reshape(*A.shape[:-2], 16, 16)
        self._lift = lift
        h = torch.tensor([[1, 1], [1, -1]], dtype=c) / math.sqrt(2)
        cx = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=c)
        E1, E2, I4 = dep(1, p1), dep(2, p2), torch.eye(4, dtype=c)
        self.S_pre, self.S_post, self.I4 = (E1 @ sup(h)).to(dv), E1.to(dv), I4.to(dv)
        self.P_pre, self.P_post = (E2 @ sup(cx)).to(dv), (E2 @ sup(cx) @ lift(I4, E1)).to(dv)
        idx = torch.arange(16)
        self.d1 = torch.tensor([0, -1, 1, 0], dtype=self.rdtype, device=dv)    # RZ phase exp(i t d), d = r - c
        self.d2 = (((idx >> 2) & 1) - (idx & 1)).to(self.rdtype).to(dv)       # RZ on b: d = r_b - c_b

    # ------------------------------------------------------------ circuit
    def angles(self, y):
        """y (B, n) -> RZ angles theta (B, G), in the order of the RZ occurrences."""
        return torch.stack([-y[:, s[1]] if s[0] == "s" else -(math.pi - y[:, s[1]]) * (math.pi - y[:, s[2]])
                            for s in self.angle_src], 1)

    def init(self, B):
        rho = torch.zeros(B, self.N, self.N, dtype=self.cdtype, device=self.device)
        rho[:, 0, 0] = 1
        return rho

    def apply(self, rho, op, theta):
        n, B, kind = self.n, rho.shape[0], op[0]
        if kind == "CX":                                                       # rho -> P rho P^T, P self-inverse
            p = self.cx_perm[op[1:]]
            return rho[:, p][:, :, p]
        x = rho.reshape(B, *(2,) * (2 * n))
        if kind == "H":
            r, c = 1 + op[1], 1 + n + op[1]
            x0, x1 = x.unbind(r)
            x = torch.stack((x0 + x1, x0 - x1), r)
            x0, x1 = x.unbind(c)
            x = torch.stack((x0 + x1, x0 - x1), c) * 0.5
        elif kind == "RZ":                                                     # rho_ij *= u_i conj(u_j)
            k, t = op[1], theta[:, op[2]]
            e = torch.polar(torch.ones_like(t), t)                             # e^{i t}
            one = torch.ones_like(e)
            ph = torch.stack((torch.stack((one, e.conj()), -1), torch.stack((e, one), -1)), -2)   # (B, 2, 2)
            shape = [B] + [1] * (2 * n)
            shape[1 + k] = shape[1 + n + k] = 2
            x = x * ph.reshape(shape)
        else:                                                                  # E1 / E2 depolarizing
            qs = op[1:2] if kind == "E1" else op[1:3]
            m = len(qs)
            p = self.p1 if m == 1 else self.p2
            if p == 0:
                return rho
            dims = [1 + q for q in qs] + [1 + n + q for q in qs]
            last = list(range(-2 * m, 0))
            xm = x.movedim(dims, last)
            t = torch.einsum("...aa->..." if m == 1 else "...abab->...", xm)
            a_c, b_c = 1 - p * 4 ** m / (4 ** m - 1), p * 2 ** m / (4 ** m - 1)
            xm = a_c * xm + b_c * t[(...,) + (None,) * (2 * m)] * self.eye[m]
            x = xm.movedim(last, dims)
        return x.reshape(B, self.N, self.N)

    def run(self, rho, theta):
        for op in self.ops:
            rho = self.apply(rho, op, theta)
        return rho

    def states_ops(self, y):
        """Op-by-op simulation (reference for the fused states())."""
        theta = self.angles(y.to(self.rdtype))
        return self.run(self.init(y.shape[0]), theta)

    def states(self, y):
        """Fused simulation: n superoperator applications (16 x 16 on a ring pair) per layer."""
        n, B = self.n, y.shape[0]
        theta = self.angles(y.to(self.rdtype))
        x = self.init(B).reshape(B, *(2,) * (2 * n))
        one = torch.ones(1, dtype=self.rdtype, device=self.device)
        for l in range(self.layers):
            ts, tz = theta[:, 2 * n * l:2 * n * l + n], theta[:, 2 * n * l + n:2 * n * (l + 1)]
            S = self.S_post @ (torch.polar(one, ts[..., None] * self.d1)[..., None] * self.S_pre)     # (B, n, 4, 4)
            I = self.I4.expand(B, 1, 4, 4)
            L = self._lift(torch.cat([S[:, :1], I.expand(B, n - 1, 4, 4)], 1), torch.cat([S[:, 1:], I], 1))
            M = self.P_post @ (torch.polar(one, tz[..., None] * self.d2)[..., None] * (self.P_pre @ L))  # (B, n, 16, 16)
            for q, (a, b) in enumerate(self.ring):
                dims = (1 + a, 1 + b, 1 + n + a, 1 + n + b)
                xm = x.movedim(dims, (1, 2, 3, 4))
                x = torch.bmm(M[:, q], xm.reshape(B, 16, -1)).reshape(xm.shape).movedim((1, 2, 3, 4), dims)
        return x.reshape(B, self.N, self.N)

    # ------------------------------------------------------------ similarity / readout
    def swap_map(self, rho):
        """Lam(rho): the per-qubit Pauli scaling of the noisy destructive SWAP test."""
        n, B = self.n, rho.shape[0]
        x = rho.reshape(B, *(2,) * (2 * n))
        for k in range(n):
            xm = x.movedim((1 + k, 1 + n + k), (1, 2))
            x = (self.swap_T @ xm.reshape(B, 4, -1)).reshape(xm.shape).movedim((1, 2), (1 + k, 1 + n + k))
        return x.reshape(B, self.N, self.N)

    def similarity(self, rho):
        """Shot mean of the SWAP test: Re Tr(rho_i rho_j) (ideal) or Re Tr(rho_i Lam(rho_j)) (noisy destructive)."""
        return overlap(rho, rho if self.swap == "ideal" else self.swap_map(rho))

    def pauli_mu(self, rho):
        """All 1- and 2-qubit Pauli expectations Re Tr(rho P), ordered as t2z: qubit k -> X, Y, Z; pair (a, b) in
        combinations order -> P_a (x) P_b."""
        n, B = self.n, rho.shape[0]
        x = rho.reshape(B, *(2,) * (2 * n))
        f = []
        for k in range(n):
            r = x.movedim((1 + k, 1 + n + k), (1, 2)).reshape(B, 2, 2, 2 ** (n - 1), 2 ** (n - 1))
            r = torch.diagonal(r, dim1=-2, dim2=-1).sum(-1)
            f.append(torch.einsum("bij,pji->bp", r, self.P1).real)
        for a, b in self.pairs:
            r = x.movedim((1 + a, 1 + b, 1 + n + a, 1 + n + b), (1, 2, 3, 4)).reshape(B, 4, 4, 2 ** (n - 2), 2 ** (n - 2))
            r = torch.diagonal(r, dim1=-2, dim2=-1).sum(-1)
            f.append(torch.einsum("bij,pji->bp", r, self.P2).real)
        return torch.cat(f, 1)


def overlap(r1, r2):
    """K_ij = Re Tr(r1_i r2_j) = Re sum_ab r1_i[a,b] conj(r2_j[a,b]) (r2 Hermitian)."""
    return (r1.reshape(r1.shape[0], -1) @ r2.reshape(r2.shape[0], -1).conj().T).real


def binom_estimate(mu, shots, gen):
    """mu in [-1, 1] -> 2 Binomial(shots, (1 + mu)/2) / shots - 1 (probability clipped only against roundoff)."""
    p = ((1 + mu.detach().double()) / 2).clamp(0, 1)
    return (2 * torch.binomial(torch.full_like(p, shots), p, generator=gen) / shots - 1).to(mu.dtype)


def sample_symmetric(K, shots, gen):
    """One SWAP-test estimate per unordered pair i < j, used for (i, j) and (j, i); diagonal kept exact (self-pairs are
    masked out of NT-Xent)."""
    B = K.shape[0]
    iu = torch.triu_indices(B, B, 1, device=K.device)
    est = binom_estimate(K[iu[0], iu[1]], shots, gen)
    Ks = K.detach().clone()
    Ks[iu[0], iu[1]] = est
    Ks[iu[1], iu[0]] = est
    return Ks


def ntxent(sim, tau):
    """t2z.ntxent without the float32 cast (same value in float32; lets checks run in float64)."""
    n = sim.shape[0] // 2
    sim = (sim / tau).masked_fill(torch.eye(2 * n, dtype=torch.bool, device=sim.device), float("-inf"))
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(n)]).to(sim.device)
    return torch.nn.functional.cross_entropy(sim, target)


# ------------------------------------------------------------ approach A
def loss_A(model, y, tau, shots, gen, exact=False):
    """Returns (loss, K_exact, K_sampled). Forward value uses the sampled K; backward is the analytic noisy-channel
    Jacobian (straight-through on the shot noise)."""
    rho = model.states(y)
    K = model.similarity(rho)
    if exact:
        return ntxent(K, tau), K, K
    Ks = sample_symmetric(K, shots, gen)
    return ntxent(K + (Ks - K).detach(), tau), K, Ks
