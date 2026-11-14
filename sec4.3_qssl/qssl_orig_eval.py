"""Linear evaluation of original-configuration QSSL encoders (qssl_train.py with QNN=1, PH=1): representation = the 8
<Z_i> of the trainable quantum representation layer (before the projection head), computed with the exact simulation
in qssl_fast_qnn.py. Same protocol as kernel_eval_val.py: val_acc (probe on the 90% stratified split, best validation
accuracy), best_test_split (same probe, best test accuracy), best_test_full (probe on the full training set, best test
accuracy; the protocol of the 1000-epoch curve), all over 100 probe epochs.
Usage: python3 -u qssl_orig_eval.py --ckpt ckpt400/qssl_orig_t0.5/seed0/ep100.pth"""
import argparse, os
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
import nqessl_fast as nf
from dim_eval_val import stratified_split, VAL_FRACTION, SPLIT_SEED
from kernel_eval_val import probe
from qssl_fast_qnn import qssl_z


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(*list(models.resnet18(weights=None).children())[:-1])
        self.fc = nn.Linear(512, 8, bias=True)

    def forward(self, x):
        return torch.sigmoid(self.fc(self.features(x).flatten(1))) * np.pi


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--classes", choices=["0-4", "0-9", "0-99"], default="0-4")
    p.add_argument("--eval_epochs", type=int, default=100)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = int(os.environ.get("NUM_WORKERS", len(os.sched_getaffinity(0))))
    state = torch.load(args.ckpt, map_location="cpu")
    enc = Backbone()
    missing, unexpected = enc.load_state_dict(state, strict=False)
    assert not missing and unexpected == ["qrl.weights"], (missing, unexpected)
    enc.to(device)
    w = state["qrl.weights"].double()
    to_tensor = transforms.ToTensor()
    y_tr, l_tr = nf.encoder_outputs(enc, nf.class_subset(nf.cifar(args.classes, True, to_tensor), args.classes), device, workers)
    y_te, l_te = nf.encoder_outputs(enc, nf.class_subset(nf.cifar(args.classes, False, to_tensor), args.classes), device, workers)
    with torch.no_grad():
        f_tr = torch.cat([qssl_z(y_tr[i:i + 4096].cpu(), w) for i in range(0, len(y_tr), 4096)]).float()
        f_te = torch.cat([qssl_z(y_te[i:i + 4096].cpu(), w) for i in range(0, len(y_te), 4096)]).float()
    tr, va = stratified_split(l_tr, VAL_FRACTION, SPLIT_SEED)
    nc_ = {"0-4": 5, "0-9": 10, "0-99": 100}[args.classes]
    val_acc, split_test = probe(f_tr[tr], l_tr[tr], f_te, l_te, nc_, args.eval_epochs, device, f_tr[va], l_tr[va])
    _, full_test = probe(f_tr, l_tr, f_te, l_te, nc_, args.eval_epochs, device)
    print(f"VALRESULT model=qssl_orig ckpt={args.ckpt} readout=z_qnn features=8 val_acc={val_acc:.2f} "
          f"best_test_split={split_test:.2f} best_test_full={full_test:.2f}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
