"""
t2n.py: noisy-simulation version of the ZZ depth-3 experiment (t2z.py / t2z16.py), simple CNN, d = 8 qubits.
Pipeline (data splits, augmentations, Adam 1e-3 / wd 1e-6, batch 32, 100 epochs, two views encoded separately,
linear evaluation with validation-selected checkpoint) is imported unchanged from t2z16.py; only the quantum part
differs (see noisyzz.py):
  pretraining: exact noisy density-matrix states (p1 after H/RZ, joint p2 after CNOT), K = Re Tr(rho_i rho_j) estimated
    with a SWAP test (--swap ideal, or destructive with gate and readout noise) of --shots shots per unordered pair,
    resampled every iteration, used directly in NT-Xent; gradient --grad A (sampled forward, analytic surrogate backward).
  evaluation: frozen encoder, same gate noise on all splits, each of the 276 Pauli features estimated independently
    with --shots shots (mu_hat = 2 Binomial(S, (1+mu)/2)/S - 1), sampled once and cached; no feature preprocessing
    (as in the noiseless runs); new linear classifier; checkpoint by validation accuracy.
Seeds: --seed (model / data order / augmentation) and --shot_seed (pretraining shots; feature shots use shot_seed + 1).

Usage: python3 -u t2n.py --dataset c10_09 --temperature 0.1 --seed 0 --grad A
"""
import argparse
import os
import time

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from noisyzz import NoisyZZ, binom_estimate, loss_A
from t2z16 import (DATASETS, Encoder, TwoCropsTransform, augmentation, linear_eval, load, set_seed,
                   validation_split)

CDTYPES = {"c64": torch.complex64, "c128": torch.complex128}


def pretrain(encoder, model, args, device, workers, state_path, gen):
    optimizer = optim.Adam(encoder.parameters(), lr=1e-3, weight_decay=1e-6)
    train, _ = load(args.dataset, "pretrain", TwoCropsTransform(augmentation(96 if args.dataset == "stl10" else 32)))
    if args.train_size:
        train = Subset(train, range(min(args.train_size, len(train))))
    loader = DataLoader(train, batch_size=32, shuffle=True, num_workers=workers, pin_memory=True,
                        persistent_workers=workers > 0)
    start_epoch = 1
    if os.path.exists(state_path):
        state = torch.load(state_path, map_location=device)
        encoder.load_state_dict(state["encoder"])
        optimizer.load_state_dict(state["optimizer"])
        gen.set_state(state["shot_rng"].cpu())                                 # RNG states must be CPU ByteTensors
        torch.set_rng_state(state["torch_rng"].cpu())
        start_epoch = state["epoch"] + 1
        print(f"Resumed from epoch {state['epoch']}")
    print(f"Pretraining on {len(train)} images, gradient approach {args.grad}")
    start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        encoder.train()
        total = 0
        for (v1, v2), _ in loader:
            y = torch.cat([encoder(v1.to(device)), encoder(v2.to(device))])
            optimizer.zero_grad()
            loss = loss_A(model, y, args.temperature, args.shots, gen)[0]
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"Epoch [{epoch}/{args.epochs}], Average Loss: {total / len(loader):.4f}, "
              f"Elapsed: {(time.time() - start) / 60:.1f} min", flush=True)
        torch.save({"encoder": encoder.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                    "shot_rng": gen.get_state(), "torch_rng": torch.get_rng_state()}, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)


@torch.no_grad()
def features(encoder, model, name, split, device, workers, shots, gen, chunk=64):
    """Noisy states -> exact mu = Re Tr(rho P) -> one finite-shot estimate per feature (cached)."""
    encoder.eval()
    ds, offset = load(name, split, transforms.ToTensor())
    fs, labels = [], []
    for img, label in DataLoader(ds, batch_size=512, shuffle=False, num_workers=workers):
        y = encoder(img.to(device))
        for i in range(0, len(y), chunk):
            mu = model.pauli_mu(model.states(y[i:i + chunk])) * model.feat_scale
            fs.append(binom_estimate(mu, shots, gen).float() if shots else mu.float())
        labels.append(label - offset)
    return torch.cat(fs), torch.cat(labels).to(device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(DATASETS), required=True)
    p.add_argument("--dim", type=int, default=8)
    p.add_argument("--temperature", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--grad", choices=["A"], required=True)
    p.add_argument("--p1", type=float, default=1e-4)
    p.add_argument("--p2", type=float, default=1e-3)
    p.add_argument("--shots", type=int, default=1024)
    p.add_argument("--swap", choices=["ideal", "destructive"], default="ideal", help="SWAP-test circuit noise model")
    p.add_argument("--readout_err", type=float, default=0.0, help="symmetric bit-flip readout error (SWAP test + features)")
    p.add_argument("--shot_seed", type=int, default=None, help="default 1000 + seed")
    p.add_argument("--precision", choices=list(CDTYPES), default="c64")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--eval_epochs", type=int, default=100)
    p.add_argument("--train_size", type=int, default=0, help="smoke tests only")
    p.add_argument("--tag", default="")
    args = p.parse_args()
    if args.shot_seed is None:
        args.shot_seed = 1000 + args.seed
    sw = ("_dsw" if args.swap == "destructive" else "") + (f"_ro{args.readout_err:g}" if args.readout_err else "")
    if (args.p1, args.p2) != (1e-4, 1e-3):                                     # non-default gate error in the name
        sw += f"_p{args.p1:g}_{args.p2:g}"
    name = f"{args.dataset}_nzz3_d{args.dim}_tau{args.temperature}_seed{args.seed}_{args.grad}{sw}{args.tag}"
    res_path, enc_path, state_path = f"./results/{name}.res", f"./encoders/{name}.pth", f"./ckpt/{name}.pth"
    if os.path.exists(res_path):
        print(f"{res_path} exists, nothing to do")
        return
    tau = args.temperature
    args.temperature = float(tau)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert torch.cuda.is_available() or args.train_size, "no visible GPU (a full run on the CPU would take days)"
    workers = int(os.environ.get("NUM_WORKERS", len(os.sched_getaffinity(0))))
    torch.backends.cudnn.benchmark = True
    print(f"{name}: device={device} workers={workers} config={vars(args)}")

    set_seed(args.seed)
    encoder = Encoder(args.dim, sigmoid=True).to(device)
    model = NoisyZZ(args.dim, 3, args.p1, args.p2, CDTYPES[args.precision], device, args.swap, args.readout_err)
    gen = torch.Generator(device=device)
    gen.manual_seed(args.shot_seed)
    print(f"Encoder: simple CNN -> Linear(64, {args.dim}) -> sigmoid*pi -> noisy ZZ depth 3 "
          f"(p1={args.p1}, p2={args.p2}, {args.shots} shots, {args.precision}, swap={args.swap}, "
          f"readout_err={args.readout_err}, swap alphas={model.swap_alpha})")
    if os.path.exists(enc_path):
        encoder.load_state_dict(torch.load(enc_path, map_location=device))
        print(f"Loaded {enc_path}")
    else:
        pretrain(encoder, model, args, device, workers, state_path, gen)
        torch.save(encoder.state_dict(), enc_path)
        os.remove(state_path)

    fgen = torch.Generator(device=device)
    fgen.manual_seed(args.shot_seed + 1)
    f_train, l_train = features(encoder, model, args.dataset, "train", device, workers, args.shots, fgen)
    f_test, l_test = features(encoder, model, args.dataset, "test", device, workers, args.shots, fgen)
    tr, va = validation_split(l_train)
    tr, va = tr.to(device), va.to(device)
    f_tr, f_va = f_train[tr], f_train[va]
    del f_train
    print(f"Linear evaluation: {f_tr.shape[1]} features, train {tr.sum().item()}, "
          f"validation {va.sum().item()}, test {len(l_test)}")
    val_acc, test_acc, epoch, best_test, best_epoch = linear_eval(
        (f_tr, l_train[tr]), (f_va, l_train[va]), (f_test, l_test), len(DATASETS[args.dataset][1]), args.eval_epochs,
        device)
    print(f"T2_RESULT {name}: validation {val_acc:.2f}%, test {test_acc:.2f}% (epoch {epoch}), "
          f"best test {best_test:.2f}% (epoch {best_epoch})")
    with open(res_path, "w") as f:
        f.write(f"{args.dataset} nzz3_{args.grad} {args.dim} {tau} {args.seed} {val_acc:.2f} {test_acc:.2f} {epoch} "
                f"{best_test:.2f} {best_epoch} shot_seed={args.shot_seed} p1={args.p1} p2={args.p2} shots={args.shots} "
                f"{args.precision} swap={args.swap} ro={args.readout_err}\n")


if __name__ == "__main__":
    main()
