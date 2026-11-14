"""
One long-format CSV of the whole noise-as-temperature analysis (ZZ3, d = 8, simple CNN; 5 seeds; population std):
  section = training           : noiseless / weak / strong noise at the training tau, strong noise at the compensated
                                 tau (tau x a), noiseless at the effective tau (tau / a)
  section = train_feature_swap : encoders trained with weak or strong noise, linear probe on weak / strong / exact features
  section = kernel_shrink      : K_noisy = c + a K_ideal fit on 2,000 test images x 2 views (per trained encoder)
Settings: CIFAR-10 (0-9) tau 0.1, CIFAR-100 tau 0.1, STL-10 tau 0.2 (the paper; the STL-10 tau 0.05 row of the original was dropped).
Noise: weak p1 1e-4 / p2 1e-3, strong p1 1e-3 / p2 1e-2; both with the noisy destructive SWAP test and 1% readout error.
All accuracies from this server (CIFAR-10 noiseless tau 0.1 from ~/NQESSL_zz). Writes why_stl/noise_temperature_all.csv.
Usage: python3 why_stl/export_noise_temperature.py
"""
import csv
import glob
import os

import numpy as np

# release: run from runs/cnn; every noiseless, weak and strong run (t2z.py, t2z16.py, t2n.py) writes ./results there
HERE = "why_stl"
R = "results"
X = os.path.join(HERE, "cross")
ZZ = "results"   # was ~/NQESSL_zz/results (t2z.py, CIFAR-10 noiseless tau 0.1)
W, S = "_A_dsw_ro0.01", "_A_dsw_ro0.01_p0.001_0.01"
# dataset label, file prefix, training tau, compensated tau, effective tau, kernel-shrink csv
SETTINGS = [("CIFAR-10", "c10_09", "0.1", "0.035", "0.28", "kernel_shrink.csv"),
            ("CIFAR-100", "c100", "0.1", "0.035", "0.28", "kernel_shrink.csv"),
            ("STL-10", "stl10", "0.2", "0.069", "0.58", "kernel_shrink_stl10_tau0.2.csv")]


def res(pattern):
    files = sorted(glob.glob(pattern))
    return np.array([[float(v) for v in np.array(open(f).read().split())[[5, 6, 8]]] for f in files]), len(files)


rows = []


def acc_row(section, ds, tau, cond, tau_run, trained, feat, pattern):
    a, n = res(pattern)
    rows.append({"section": section, "dataset": ds, "tau_selected": tau, "condition": cond, "tau_run": tau_run,
                 "trained_with": trained, "features": feat, "n": n,
                 "val_mean": f"{a[:, 0].mean():.2f}",
                 "test_valsel_mean": f"{a[:, 1].mean():.2f}", "test_valsel_std_pop": f"{a[:, 1].std():.2f}",
                 "best_test_mean": f"{a[:, 2].mean():.2f}", "best_test_std_pop": f"{a[:, 2].std():.2f}"})


for ds, p, t, tc, te, kfile in SETTINGS:
    nl = f"{ZZ}/{p}_zz3_d8_tau{t}_seed[0-4].res" if p == "c10_09" and t == "0.1" else f"{R}/{p}_zz3_d8_tau{t}_seed[0-4].res"
    acc_row("training", ds, t, "noiseless", t, "noiseless", "exact", nl)
    acc_row("training", ds, t, "weak noise", t, "weak", "weak", f"{R}/{p}_nzz3_d8_tau{t}_seed[0-4]{W}.res")
    acc_row("training", ds, t, "strong noise", t, "strong", "strong", f"{R}/{p}_nzz3_d8_tau{t}_seed[0-4]{S}.res")
    acc_row("training", ds, t, "strong noise, compensated tau (tau x a)", tc, "strong", "strong",
            f"{R}/{p}_nzz3_d8_tau{tc}_seed[0-4]{S}.res")
    acc_row("training", ds, t, "noiseless at effective tau (tau / a)", te, "noiseless", "exact",
            f"{R}/{p}_zz3_d8_tau{te}_seed[0-4].res")
    for tr, suf in (("weak", W), ("strong", S)):
        for f in ("weak", "strong", "exact"):
            pat = (f"{R}/{p}_nzz3_d8_tau{t}_seed[0-4]{suf}.res" if f == tr
                   else f"{X}/{p}_nzz3_d8_tau{t}_seed[0-4]{suf}__feat_{f}.res")
            acc_row("train_feature_swap", ds, t, f"trained {tr}, {f} features", t, tr, f, pat)

shrink = []
for ds, p, t, tc, te, kfile in SETTINGS:
    k = [r for r in csv.DictReader(open(f"{HERE}/{kfile}")) if r["dataset"] == p and r["tau"] == t]
    for tr in ("weak", "strong"):
        for kn in ("ideal", "weak", "strong"):
            z = [r for r in k if r["trained_with"] == tr and r["kernel"] == kn]
            g = lambda q: np.array([float(r[q]) for r in z])
            shrink.append({"section": "kernel_shrink", "dataset": ds, "tau_selected": t, "trained_with": tr, "kernel": kn,
                           "n": len(z), "fit_a_mean": f"{g('fit_a').mean():.4f}", "fit_a_std_pop": f"{g('fit_a').std():.4f}",
                           "fit_c_mean": f"{g('fit_c').mean():.4f}", "tau_eff_mean": f"{g('tau_eff').mean():.4f}",
                           "spearman_vs_ideal_mean": f"{g('spearman_vs_ideal').mean():.4f}",
                           "pos_mean": f"{g('pos_mean').mean():.4f}", "neg_diff_mean": f"{g('neg_diff_mean').mean():.4f}",
                           "gap_over_tau_mean": f"{g('gap_over_tau').mean():.3f}"})

fields = list(rows[0]) + [k for k in shrink[0] if k not in rows[0]]
with open(f"{HERE}/noise_temperature_all.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
    w.writerows(shrink)
print(f"{len(rows) + len(shrink)} rows -> {HERE}/noise_temperature_all.csv")
for r in rows:
    if r["section"] == "training":
        print(f"{r['dataset']:9s} tau {r['tau_selected']:4s} {r['condition']:42s} tau_run {r['tau_run']:6s} n={r['n']} "
              f"best {r['best_test_mean']} ± {r['best_test_std_pop']}  testval {r['test_valsel_mean']}")
for r in shrink:
    if r["kernel"] == "strong" and r["trained_with"] == "strong":
        print(f"{r['dataset']:9s} tau {r['tau_selected']:4s} a(strong) {r['fit_a_mean']} tau_eff {r['tau_eff_mean']} spearman {r['spearman_vs_ideal_mean']}")
