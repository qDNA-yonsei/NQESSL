"""
Contrastive pretraining with a quantum-state fidelity as the similarity. Everything except the similarity k(y, y') is
identical to hz_classical.py: encoder (ResNet-18 or the lightweight CNN) -> d -> y = sigmoid * pi, NT-Xent with k / tau,
Adam 1e-3, wd 1e-6, batch 32, same augmentation, checkpoints and resume.

Kernels (all equal to 1 at y = y'):
  HZ  : prod_a cos^2((y_a - y'_a) / 2), the HZ product state
  full  : ring ZZ embedding of depth l = 1 (Unitary.ZZEmbedding_1), d = 8 qubits as a state vector
  full2 .. full6 : the same embedding layer applied l = 2 .. 6 times
  For d != 8 the ring ZZ fidelity is computed exactly without the 2^d state vector (zz_ring.py).

Usage: python3 -u kernel_ssl.py --kernel full3 --dim 8 --temperature 0.1 --seed 0 --epochs 100 --ckpt_dir DIR --resume
"""
import argparse
import os

import numpy as np
import torch

import nqessl_fast as nf
import hz_classical as nc


class ZZDepth(nf.Embedding):
    """Ring ZZ embedding of the paper repeated `layers` times (Unitary.ZZEmbedding_2 for layers = 2):
    |y> = [D(y) H^{(x)8}]^layers |0>, with D(y) the diagonal Z / ring-ZZ phases of nf.Embedding('full')."""

    def __init__(self, layers):
        super().__init__("full")
        self.layers = layers
        h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64) / np.sqrt(2)
        H = h
        for _ in range(nf.N - 1):
            H = torch.kron(H, h)
        self.register_buffer("H", H.to(torch.complex128))      # H^{(x)8}, 256 x 256

    def states(self, y):
        d = torch.exp(1j * self.phases(y))
        psi = d / np.sqrt(2 ** nf.N)                              # first layer: D H|0>
        for _ in range(self.layers - 1):
            psi = d * (psi @ self.H)                              # next layer: D H psi
        return psi


def make_kernel(args):
    if args.kernel in ("full2", "full3", "full4", "full5", "full6"):
        if args.dim != 8:      # ring of d qubits without the state vector (transfer-matrix fidelity, zz_ring.py)
            import zz_ring
            return zz_ring.ZZRing(args.dim, int(args.kernel[-1]))
        return ZZDepth(int(args.kernel[-1]))
    if args.kernel == "full" and args.dim != 8:
        # ring ZZ depth 1 (the paper's ZZEmbedding_1) on d qubits: transfer-matrix fidelity, zz_ring.py
        import zz_ring
        return zz_ring.ZZRing(args.dim, 1)
    if args.kernel == "full":
        # full = 8-qubit ZZEmbedding_1 of the paper (ZZ terms on the 8 ring pairs)
        assert args.dim == 8, "8-qubit ZZ embeddings use an 8-dim encoder output"
        return nf.Embedding(args.kernel)
    return nc.ProductEmbedding()   # HZ


def add_kernel_args(p):
    p.add_argument("--kernel", choices=["HZ", "full", "full2", "full3", "full4", "full5", "full6"], required=True)
    p.add_argument("--dim", type=int, required=True)
    p.add_argument("--encoder", choices=["resnet18", "simplecnn"], default="resnet18")


def main():
    p = argparse.ArgumentParser()
    add_kernel_args(p)
    p.add_argument("--temperature", type=float, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--ckpt_dir", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--train_size", type=int, default=50000)
    p.add_argument("--classes", choices=["0-9", "0-4", "0-99", "stl10"], default="0-4")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = int(os.environ.get("NUM_WORKERS", len(os.sched_getaffinity(0))))
    print(f"encoder={args.encoder} kernel={args.kernel} dim={args.dim} tau={args.temperature} "
          f"seed={args.seed} device={device} workers={workers}", flush=True)
    nf.set_seed(args.seed)
    encoder, emb = nc.Encoder(args.dim, args.encoder).to(device), make_kernel(args).to(device)
    nf.pretrain(encoder, emb, args, device, workers)


if __name__ == "__main__":
    main()
