"""
Why is STL-10 robust? Part 2: separate the training effect of gate noise from its evaluation (feature) effect.
Loads a trained noisy encoder and redoes the linear evaluation of noisy_ssl.py with a different feature noise model:
  --feat weak   : p1 1e-4, p2 1e-3, 1% readout, 1024 shots per feature (= the weak runs' evaluation)
  --feat strong : p1 1e-3, p2 1e-2, 1% readout, 1024 shots (= the strong runs' evaluation)
  --feat exact  : noiseless states, exact expectations (no shots, no readout error)
Feature shots use shot_seed + 1 = 1001 + seed, as in noisy_ssl.py. Writes results/appI/cross/<encoder>__feat_<feat>.res with the
noisy_ssl.py columns (dataset, method, d, tau, seed, val, test at val epoch, epoch, best test, epoch).
Usage: python3 eval_cross.py --encoder c10_09_nzz3_d8_tau0.1_seed0_A_dsw_ro0.01 --ckpt CKPT --feat strong
       (--encoder: the run name of noisy_ssl.py; CKPT: its encoder, from noisy_ssl.py --mode train)
"""
import argparse
import os
import sys

import torch

HERE = "results/appI"   # outputs, relative to the repository root
from noisyzz import NoisyZZ                                         # noqa: E402
from noisy_ssl import features                                            # noqa: E402
from cnn_base import DATASETS, Encoder, linear_eval, validation_split  # noqa: E402

FEAT = {"weak": (1e-4, 1e-3, 0.01, 1024), "strong": (1e-3, 1e-2, 0.01, 1024), "exact": (0.0, 0.0, 0.0, 0)}

p = argparse.ArgumentParser()
p.add_argument("--encoder", required=True, help="run name of noisy_ssl.py: <dataset>_nzz3_d8_tau<T>_seed<S>_<noise>")
p.add_argument("--ckpt", required=True, help="the encoder of that run")
p.add_argument("--feat", choices=list(FEAT), required=True)
args = p.parse_args()
os.makedirs(f"{HERE}/cross", exist_ok=True)
out = f"{HERE}/cross/{args.encoder}__feat_{args.feat}.res"
if os.path.exists(out):
    print(f"{out} exists"); sys.exit(0)
dataset, tau, seed = args.encoder.split("_nzz3")[0], args.encoder.split("_tau")[1].split("_")[0], int(args.encoder.split("_seed")[1].split("_")[0])
p1, p2, ro, shots = FEAT[args.feat]
dev = torch.device("cuda")
workers = int(os.environ.get("NUM_WORKERS", len(os.sched_getaffinity(0))))
enc = Encoder(8, sigmoid=True).to(dev)
enc.load_state_dict(torch.load(args.ckpt, map_location=dev))
model = NoisyZZ(8, 3, p1, p2, torch.complex64, dev, "destructive", ro)
fgen = torch.Generator(device=dev)
fgen.manual_seed(1001 + seed)
f_train, l_train = features(enc, model, dataset, "train", dev, workers, shots, fgen)
f_test, l_test = features(enc, model, dataset, "test", dev, workers, shots, fgen)
tr, va = validation_split(l_train)
tr, va = tr.to(dev), va.to(dev)
r = linear_eval((f_train[tr], l_train[tr]), (f_train[va], l_train[va]), (f_test, l_test), len(DATASETS[dataset][1]), 100, dev)
line = f"{dataset} nzz3_A 8 {tau} {seed} {r[0]:.2f} {r[1]:.2f} {r[2]} {r[3]:.2f} {r[4]} encoder={args.encoder} feat={args.feat}"
print(line)
open(out, "w").write(line + "\n")
