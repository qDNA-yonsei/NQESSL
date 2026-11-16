"""
plot_hist_q.py tau<T> restyled: top row SimCLR (without projection head; was with head until 2026-10-24), HZ, ZZ depth 1/2/3; bottom row, under HZ / ZZ, the simple-CNN classical kernels
(C10 0-9 winners: poly-2 / poly-3 nosig, RBF / RFF gamma 0.25 sig, NQESSL_ck_cnn/analysis_align). Shared y axis,
no figure title, no accuracies, SimCLR centred vertically between the two rows, legend in the empty space above it. y axis (0, 12). Seed 0, 50 bins over each shown range (poly-2: width 0.02), density.
r18: the same figure for ResNet-18 (SimCLR w/o ph / HZ / ZZ trained with simclr_train.py / hz_classical.py / kernel_ssl.py, histograms by
runs/figures/q_resnet (align_unif_r.py); kernels from runs/figures/ck_resnet (align_unif_ck.py resnet18); tau 0.1 only)
-> runs/figures/fig_hist_r18_tau0.1_v2_c10_d8.{png,pdf}.
Usage: python3 plot_hist_q_v2.py [T] [bw] [r18] [y<YMAX>] [nosig] [name=<file>] [rbfg<gamma>] [rffg<gamma>] (default 0.1; rbfg0.05 / rffg0.05: RBF / RFF panel at gamma 0.05 (same file name); nosig: RBF / RFF without sigmoid, file suffix _nosig; y16: y axis (0, 16), file suffix _y16; bw: every panel at bin width 0.02 instead of 50 bins per range)
-> fig_hist_q_tau<T>_v2[_bw]_c10_d8.{png,pdf}
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import os
import sys

import torch

RUNS = os.environ.get("NQESSL_RUNS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs"))   # run root of the pipeline scripts
FIGD = os.path.join(RUNS, "figures")        # figure files (was ~/NQESSL_zz/analysis_align and NQESSL_resnet_q)
OUT = os.path.join(FIGD, "q_cnn")           # align_unif_q.py output (was ~/NQESSL_zz/analysis_align)
CK = os.path.join(FIGD, "ck_cnn")           # align_unif_ck.py simplecnn output (was NQESSL_ck_cnn/analysis_align)
T = sys.argv[1] if len(sys.argv) > 1 else "0.1"
BW = 0.02 if "bw" in sys.argv[2:] else None
YARG = next((a for a in sys.argv[2:] if a.startswith("y")), None)   # e.g. y16: y axis (0, 16)
TAG = ("_bw" if BW else "") + (f"_{YARG}" if YARG else "")
ROWS = [[(OUT, "simclr", "SimCLR", "cosine similarity", None), (OUT, "hz", "HZ", None, None),
         (OUT, "zz1", r"ZZ $\ell=1$", None, None), (OUT, "zz2", r"ZZ $\ell=2$", None, None),
         (OUT, "zz3", r"ZZ $\ell=3$", None, None)],
        [None,   # SimCLR column stays alone; kernels sit under the HZ / ZZ panels
         (CK, "poly_p2_nosig", "Poly-2", "kernel similarity", 0.0),   # poly-2 = (cosine)^2 >= 0
         (CK, "poly_p3_nosig", "Poly-3", "kernel similarity", None),
         (CK, "rbf_g0.25", "RBF", "kernel similarity", None), (CK, "rff_g0.25", "RFF", "kernel similarity", None)]]
for kern in ("rbf", "rff"):   # e.g. rffg0.05 / rbfg0.05: that panel at gamma 0.05
    g = next((a[4:] for a in sys.argv[2:] if a.startswith(kern + "g")), None)
    if g:
        ROWS[1] = [p if p is None or not p[1].startswith(kern) else (p[0], f"{kern}_g{g}", *p[2:]) for p in ROWS[1]]
if "nosig" in sys.argv[2:]:   # RBF / RFF without sigmoid * pi (raw encoder output), like Poly-2 / Poly-3
    ROWS[1] = [p if p is None or not p[1].startswith(("rbf", "rff")) else (p[0], p[1] + "_nosig", *p[2:]) for p in ROWS[1]]
    TAG += "_nosig"
FIG = f"{FIGD}/fig_hist_q_tau{T}_v2{TAG}_c10_d8"
if "r18" in sys.argv[2:]:
    R18, CKR = os.path.join(FIGD, "q_resnet"), os.path.join(FIGD, "ck_resnet")   # align_unif_r.py / align_unif_ck.py resnet18 output
    swap = {OUT: R18, CK: CKR}
    qname = {"simclr": "simclr_noph_r18", "hz": "hz_r18", "zz1": "zz1_r18", "zz2": "zz2_r18", "zz3": "zz3_r18"}
    ROWS = [[p if p is None else (swap[p[0]], qname.get(p[1], p[1]) if p[0] == OUT else p[1], *p[2:]) for p in row]
            for row in ROWS]
    FIG = f"{FIGD}/fig_hist_r18_tau{T}_v2{TAG}_c10_d8"
PAIRS = [("pos", "positive", "#2a78d6"), ("neg_same", "negative, same class", "#eb6834"),
         ("neg_diff", "negative, different class", "#1baf7a")]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
NB = 50

plt.rcParams.update({"font.size": 9, "xtick.labelsize": 13, "ytick.labelsize": 13, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
COLS = max(len(row) for row in ROWS)
YMAX = float(YARG[1:]) if YARG else 12
fig = plt.figure(figsize=(4 * COLS, 3.2 * len(ROWS)))
# half-height rows, so a lone panel can sit centred between two rows; a narrow spacer column after column 0 holds the y labels of
# the HZ / kernel block, so the other gaps can be tight (their y tick labels are hidden)
gs = fig.add_gridspec(2 * len(ROWS), COLS + 1, width_ratios=[1, 0.02] + [1] * (COLS - 1), wspace=0.12, hspace=0.45,
                      left=0.045, right=0.99, top=0.93, bottom=0.1)
gcol = lambda j: j if j == 0 else j + 1
for i, row in enumerate(ROWS):
    for j, p in enumerate(row):
        if p is None:
            continue
        alone = len(ROWS) == 2 and i == 0 and ROWS[1][j] is None   # SimCLR column: centred vertically
        a = fig.add_subplot(gs[1:3, gcol(j)] if alone else gs[2 * i:2 * i + 2, gcol(j)])
        a.set_ylim(0, YMAX)
        a.set_yticks(np.arange(0, YMAX + 1e-9, 4))   # 0, 4, 8, 12(, 16)
        left = alone or j == next(k for k, q in enumerate(row) if q and not (i == 0 and ROWS[1][k] is None))
        if alone:   # axis titles only on the SimCLR panel
            a.set_ylabel("density", fontsize=16)
        if not left:   # y tick labels on SimCLR and on the leftmost panel of each row of the HZ / ZZ / kernel block
            a.tick_params(axis="y", labelleft=False)
        if alone:
            simclr = a
        d, m, name, xl, xlo = p
        r = torch.load(f"{d}/out/c10_09_{m}_d8_tau{T}_seed0.pt")
        lo, hi = r["hist_range"]
        vis = hi - (lo if xlo is None else xlo)   # shown range (poly-2: [0, 1] of its stored [-1, 1])
        nb = round((hi - lo) / BW) if BW else round(NB * (hi - lo) / vis)   # 50 bins over the shown range, or width 0.02
        w = (hi - lo) / nb
        edges = lo + w * np.arange(nb + 1)
        peak = 0
        for k, lbl, col in PAIRS:
            h = r["hist"][k].numpy()
            v = h.reshape(nb, -1).sum(1) / h.sum() / w
            peak = max(peak, v.max())
            a.stairs(v, edges, fill=True, color=col, alpha=0.22, lw=0)
            a.stairs(v, edges, color=col, lw=1.6, label=lbl)
        print(f"{name}: peak density {peak:.2f}" + ("  (above ylim)" if peak > YMAX else ""))
        a.set_xlim(lo if xlo is None else xlo, hi)
        if (lo if xlo is None else xlo) < 0:   # [-1, 1] axes: ticks every 0.5, so edge labels do not collide
            a.set_xticks([-1, -0.5, 0, 0.5, 1])
        a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace("-", "\u2212")))   # 0 / 1 instead of 0.0 / 1.0: narrow edge labels
        if xl:   # x title on SimCLR and on the kernel row (HZ / ZZ: none)
            a.set_xlabel(xl, fontsize=16)
        a.text(0.5, 0.95, name, transform=a.transAxes, ha="center", va="top", color=INK, fontsize=18)   # name inside the panel, upper centre
        a.grid(axis="y", color=GRID, lw=0.6)
lax = fig.add_subplot(gs[0, 0])   # empty half-cell above SimCLR
lax.axis("off")
lax.legend(*simclr.get_legend_handles_labels(), frameon=False, loc="upper left", fontsize=18, bbox_to_anchor=(-0.12, 1.1))
NAME = next((a[5:] for a in sys.argv[2:] if a.startswith("name=")), None)   # e.g. name=hist_simple: file name in the same folder
if NAME:
    FIG = f"{FIG.rsplit('/', 1)[0]}/{NAME}"
for ext in ("png", "pdf"):
    fig.savefig(f"{FIG}.{ext}", dpi=160)
