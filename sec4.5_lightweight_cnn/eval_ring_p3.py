"""Linear evaluation with the pauli3 readout of the ring embeddings on large n (zz_ring_p3.py); protocol of multi_eval.py (validation split,
Adam 1e-3, wd 1e-6, batch 256, 100 epochs, lr x0.1 at 60/80). Usage: eval_ring_p3.py --model full3 --dim D --ckpt CK [--lrs 3e-4 1e-4]"""
import argparse, os, time

import torch
from torchvision import transforms

import nqessl_fast as nf
import hz_classical as nc
import zz_ring, zz_ring_p3
from dim_eval_val import stratified_split, VAL_FRACTION, SPLIT_SEED
from multi_eval import probe_split_bilinear

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["full3"], required=True); p.add_argument("--dim", type=int, required=True); p.add_argument("--ckpt", required=True)
p.add_argument("--classes", default="0-9"); p.add_argument("--eval_epochs", type=int, default=100); p.add_argument("--max_samples", type=int, default=0); p.add_argument("--lrs", type=float, nargs="+", default=[1e-3])
a = p.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
workers = int(os.environ.get("NUM_WORKERS", 2))
encoder = nc.Encoder(a.dim, "simplecnn").to(device)
encoder.load_state_dict(torch.load(a.ckpt, map_location=device))
emb = zz_ring.ZZRing(a.dim, int(a.model[-1])).to(device)
n, l = emb.n, emb.l
to_tensor = transforms.ToTensor()
y_tr, l_tr = nf.encoder_outputs(encoder, nf.class_subset(nf.cifar(a.classes, True, to_tensor), a.classes), device, workers)
y_te, l_te = nf.encoder_outputs(encoder, nf.class_subset(nf.cifar(a.classes, False, to_tensor), a.classes), device, workers)
tr, va = stratified_split(l_tr, VAL_FRACTION, SPLIT_SEED)
chunk = int(os.environ.get("P3_CHUNK", max(1, min(256, int(3e8 // (n * 2 ** (6 * l + 1)))))))
def comp(y):
    out, t0 = [], time.time()
    for i in range(0, len(y), chunk):
        out.append(zz_ring_p3.compact(emb, y[i:i + chunk].to(device)).cpu())
        if (i // chunk) % max(1, 2000 // chunk) == 0:
            print(f"compact {i}/{len(y)} {time.time() - t0:.0f}s", flush=True)
    return torch.cat(out)
if a.max_samples:   # timing only
    comp(y_tr[:a.max_samples]); raise SystemExit
x_tr, x_te = comp(y_tr), comp(y_te)
F = zz_ring_p3.feature_index(n, l).shape[0]
NC = {"0-4": 5, "0-9": 10, "0-99": 100, "stl10": 10}[a.classes]
print(f"compact {x_tr.shape[1]} features {F}", flush=True)
for lr in a.lrs:
    val, ep, test, fval, ftest, btest = probe_split_bilinear(x_tr[tr], l_tr[tr], x_tr[va], l_tr[va], x_te, l_te, a.dim, NC, a.eval_epochs, device,
                                                             make_clf=lambda: zz_ring_p3.RingPauli3Linear(n, l, NC), lr=lr)
    print(f"MULTIRESULT model={a.model} classes={a.classes} dim={a.dim} ckpt={a.ckpt} readout=pauli3 features={F} best_val={val:.2f} best_test={btest:.2f} final_val={fval:.2f} final_test={ftest:.2f} lr={lr:g} test_at_val={test:.2f}", flush=True)
print("DONE", flush=True)
