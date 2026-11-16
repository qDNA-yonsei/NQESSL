"""Full training state for exact resumption: model, optimizer, epoch and every RNG stream.

Saved at the end of an epoch, so a resumed run continues with the same shuffling and augmentation
as an uninterrupted one (DataLoader workers are re-seeded from the torch RNG each epoch, so loaders
must not use persistent_workers). Bit-exact only on the same GPU model and software versions.
"""
import os
import random

import numpy as np
import torch


def save_state(path, model, optimizer, epoch):
    state = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic, so an interrupted save never corrupts the last state


def load_state(path, model, optimizer):
    """Restore everything saved by save_state; returns the epoch to start from."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["rng_python"])
    np.random.set_state(state["rng_numpy"])
    torch.set_rng_state(state["rng_torch"])
    if state["rng_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["rng_cuda"])
    print(f"Resumed from {path} (completed epoch {state['epoch']})")
    return state["epoch"] + 1


def checkpoint_due(epoch):
    """Whether epE.pth is saved after `epoch`. CKPT_SCHED=5-100-50: every 5 epochs up to 100, then every 50;
    default (earlier runs): every 5 epochs up to 400, then every 100."""
    if os.environ.get("CKPT_SCHED") == "5-100-50":
        return epoch % 5 == 0 if epoch <= 100 else epoch % 50 == 0
    return epoch % 5 == 0 if epoch <= 400 else epoch % 100 == 0
