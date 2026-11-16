"""
rep_metrics.py for the classical-kernel encoders of classical_kernels.py, with one more readout; the metrics are
rep_metrics.py's, unchanged:
  ck:METHOD   the readout each kernel model was linear-evaluated with (ClassicalKernel of classical_kernels.py, built with
              the run's seed, parsed from the checkpoint path): rbf_g*/rff_g* -> 2 d^2 random Fourier features,
              poly_p* -> exact feature map of the normalised polynomial kernel
Usage: python3 -u rep_metrics_ck.py --ckpt .../seed0/ep100.pth --dim 64 --encoder simplecnn [--no_sigmoid] --classes 0-9 \
           --readouts raw ck:rbf_g0.05 --out out.json
"""
import re

import torch

import rep_metrics as rm
from classical_kernels import ClassicalKernel

_make_readout = rm.make_readout


def make_readout(spec, args, state):
    kind, *rest = spec.split(":")
    if kind != "ck":
        return _make_readout(spec, args, state)
    seed = int(re.search(r"seed(\d+)", args.ckpt).group(1))
    emb = ClassicalKernel(rest[0], args.dim, seed)
    return lambda y: torch.cat([emb.readout(y[i:i + 4096]) for i in range(0, len(y), 4096)]).double()


rm.make_readout = make_readout

if __name__ == "__main__":
    rm.main()
