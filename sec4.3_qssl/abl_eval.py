"""Linear evaluation for the architecture-ablation table (SimCLR / QSSL x MLP-or-PQC x sigmoid x projection head; 8-dim
ResNet-18, CIFAR-10 0-4). Representation = everything before the projection head:
  simclr : fc output -> [pi*sigmoid] -> [MLP (CRL)]            (8 features)
  qssl   : fc output -> [pi*sigmoid] -> angle embedding -> [PQC] -> <Z_i>  (8 features; <Z_i> = cos(y_i) without PQC,
           exact simulation of the PQC from qssl_fast_qnn.py with it)
Prints val_acc (probe on the 90% stratified split, best validation accuracy), best_test_split (same probe, best test
accuracy; the reported number) and best_test_full (probe on the full training set), over 100 probe epochs.
Usage: python3 -u abl_eval.py --model simclr --crl --sig --ckpt CKPT"""
import argparse, os
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
import nqessl_fast as nf
from dim_eval_val import stratified_split, VAL_FRACTION, SPLIT_SEED
from kernel_eval_val import probe
from qssl_fast_qnn import qssl_z


class Rep(nn.Module):
    def __init__(self, model, crl, sig, qnn):
        super().__init__()
        self.features = nn.Sequential(*list(models.resnet18(weights=None).children())[:-1])
        self.fc = nn.Linear(512, 8, bias=True)
        self.crl = nn.Sequential(nn.Linear(8, 8), nn.LeakyReLU(), nn.Linear(8, 8), nn.LeakyReLU()) if crl else None
        self.model, self.sig, self.qnn = model, sig, qnn
        self.w = None

    def forward(self, x):
        y = self.fc(self.features(x).flatten(1))
        if self.sig: y = torch.sigmoid(y) * np.pi
        if self.crl is not None: y = self.crl(y)
        if self.model == "qssl":
            y = qssl_z(y.cpu(), self.w).to(y.device) if self.qnn else torch.cos(y.double())
        return y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["simclr", "qssl"], required=True)
    p.add_argument("--crl", action="store_true"); p.add_argument("--sig", action="store_true"); p.add_argument("--qnn", action="store_true")
    p.add_argument("--ckpt", required=True); p.add_argument("--eval_epochs", type=int, default=100)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = int(os.environ.get("NUM_WORKERS", len(os.sched_getaffinity(0))))
    state = torch.load(args.ckpt, map_location="cpu")
    rep = Rep(args.model, args.crl, args.sig, args.qnn)
    missing, unexpected = rep.load_state_dict(state, strict=False)
    assert not missing and all(k.startswith("projection_head") or k == "qrl.weights" for k in unexpected), (missing, unexpected)
    if args.qnn: rep.w = state["qrl.weights"].double()
    rep.to(device)
    tt = transforms.ToTensor()
    f_tr, l_tr = nf.encoder_outputs(rep, nf.class_subset(nf.cifar("0-4", True, tt), "0-4"), device, workers)
    f_te, l_te = nf.encoder_outputs(rep, nf.class_subset(nf.cifar("0-4", False, tt), "0-4"), device, workers)
    f_tr, f_te = f_tr.float(), f_te.float()
    tr, va = stratified_split(l_tr, VAL_FRACTION, SPLIT_SEED)
    val_acc, split_test = probe(f_tr[tr], l_tr[tr], f_te, l_te, 5, args.eval_epochs, device, f_tr[va], l_tr[va])
    _, full_test = probe(f_tr, l_tr, f_te, l_te, 5, args.eval_epochs, device)
    print(f"VALRESULT model={args.model} crl/qnn={args.crl or args.qnn} sig={args.sig} ckpt={args.ckpt} features=8 "
          f"val_acc={val_acc:.2f} best_test_split={split_test:.2f} best_test_full={full_test:.2f}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
