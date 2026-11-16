"""
Non-zero k-qubit Pauli readouts of the HZ (Z-rotation-only) embedding, any number of qubits d.
The state is a product state with <X_a> = cos y_a, <Y_a> = -sin y_a, <Z_a> = 0, so the only non-zero Pauli
expectations are products of X / Y values over a subset of qubits:
  k1 : (<X_a>, <Y_a>)                                   2d features
  k2 : k1 + <P_a Q_b>, P, Q in {X, Y}, all pairs         2d + 4 C(d,2)
  k3 : k2 + <P_a Q_b R_c>, all triples                   2d + 4 C(d,2) + 8 C(d,3)
"""
import itertools

import torch


def product_features(y, k):
    """Non-zero Pauli expectations up to k qubits, as products of v_a = (cos y_a, -sin y_a)."""
    y = y.double()
    v = torch.stack([torch.cos(y), -torch.sin(y)], dim=-1)            # (B, d, 2)
    d = y.shape[1]
    out = [v.flatten(1)]
    if k >= 2:
        a, b = torch.tensor(list(itertools.combinations(range(d), 2))).T
        out.append((v[:, a, :, None] * v[:, b, None, :]).flatten(1))
    if k >= 3:
        a, b, c = torch.tensor(list(itertools.combinations(range(d), 3))).T
        out.append((v[:, a, :, None, None] * v[:, b, None, :, None] * v[:, c, None, None, :]).flatten(1))
    return torch.cat(out, 1).float()
