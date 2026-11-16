"""Train / eval steps of the self-contained scripts classical_kernels.py and noisy_ssl.py, in the same layout as the rest
of the code:
  --mode train --ckpt_dir K   pretrain; K/ep<epochs>.pth = final encoder, K/state_last.pth = resume state (removed at
                              the end), K/config.json = the run's arguments (also the run's settings)
  --mode eval  --ckpt FILE    linear evaluation of a trained encoder; prints one "RUNRESULT name key=value ..." line and,
                              with --res PATH, writes the result line (dataset method d tau seed val test_at_val epoch
                              best_test epoch; column 9 = best test) to PATH
"""
import json
import os
import sys

import torch


def add_args(p):
    p.add_argument("--mode", choices=["train", "eval"], required=True)
    p.add_argument("--ckpt_dir", help="train: output folder")
    p.add_argument("--ckpt", help="eval: encoder checkpoint (ep<epochs>.pth of a --mode train run)")
    p.add_argument("--res", help="eval: also write the result line to this file")


def check_args(args):
    if args.mode == "train" and not args.ckpt_dir:
        sys.exit("--mode train needs --ckpt_dir")
    if args.mode == "eval" and not args.ckpt:
        sys.exit("--mode eval needs --ckpt")


def train_paths(args):
    """(final encoder path, resume-state path), or (None, None) when the final encoder already exists."""
    os.makedirs(args.ckpt_dir, exist_ok=True)
    final = os.path.join(args.ckpt_dir, f"ep{args.epochs}.pth")
    if os.path.exists(final):
        print(f"{final} exists, nothing to do")
        return None, None
    return final, os.path.join(args.ckpt_dir, "state_last.pth")


def finish_training(encoder, args, final, state_path, script):
    torch.save(encoder.state_dict(), final)
    if os.path.exists(state_path):
        os.remove(state_path)
    with open(os.path.join(args.ckpt_dir, "config.json"), "w") as f:
        json.dump({"script": os.path.basename(script), **vars(args)}, f, indent=1)
    print(f"Saved {final}")


def load_encoder(encoder, args, device):
    encoder.load_state_dict(torch.load(args.ckpt, map_location=device))
    print(f"Loaded {args.ckpt}")


def report(name, args, result, line):
    """result = (best_val, test_at_val, epoch, best_test, best_epoch); line = the .res line."""
    val_acc, test_acc, epoch, best_test, best_epoch = result
    print(f"RUNRESULT {name} best_val={val_acc:.2f} test_at_val={test_acc:.2f} epoch={epoch} "
          f"best_test={best_test:.2f} best_epoch={best_epoch}", flush=True)
    if args.res:
        os.makedirs(os.path.dirname(args.res) or ".", exist_ok=True)
        with open(args.res, "w") as f:
            f.write(line + "\n")
