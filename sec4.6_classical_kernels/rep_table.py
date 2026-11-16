"""Representation metrics, mean ± population std over the finished seeds.
Usage: python3 rep_table.py SETTING [--raw]   (SETTING = resnet8 | resnet16 | simple8;
       default: each model's linear-evaluation representation(s); --raw: the raw encoder output of every model)"""
import glob, json, os, re, sys, statistics as st
setting = sys.argv[1]; raw_only = "--raw" in sys.argv
cols = [("features", "feat", 0), ("eff_rank", "eff.rank", 1), ("part_ratio", "part.ratio", 1), ("twonn_id", "TwoNN ID", 1),
        ("top1_var", "top-1 var", 2), ("n90", "n90", 0), ("n99", "n99", 0), ("spec_alpha", "alpha", 2),
        ("cos_intra", "cos intra", 3), ("cos_inter", "cos inter", 3), ("fisher", "Fisher", 3), ("silhouette", "silh.", 3),
        ("knn_acc", "kNN %", 1), ("ncm_acc", "NCM %", 1), ("align", "align", 3), ("uniform", "uniform", 2)]
names = [l.split("|")[0].strip() for l in open(f"results/rep_metrics/rep_list_{setting}.txt") if l.strip()]
rows = []
for name in names:
    data = [json.load(open(f)) for f in sorted(glob.glob(f"results/rep_metrics/{setting}/{name}_s*.json"))]
    if not data: continue
    for ro in data[0]:
        if (ro == "raw") != raw_only and not (ro == "raw" and name.startswith("simclr") and not raw_only): continue
        vals = {k: [d[ro][k] for d in data if ro in d] for k, _, _ in cols}
        rows.append((f"{name} [{ro}]", len(data), vals))
print(f"{setting}: {'raw encoder output' if raw_only else 'linear-evaluation representation'} (mean ± population std)")
w = max(len(r[0]) for r in rows) + 2
print(f"{'model [readout]':{w}s}{'n':>3s}" + "".join(f"{h:>15s}" for _, h, _ in cols))
for label, n, vals in rows:
    cells = "".join((f"{st.mean(v):.{d}f}" + (f"±{st.pstdev(v):.{d}f}" if k != "features" and n > 1 else "")).rjust(15) for (k, _, d), v in ((c, vals[c[0]]) for c in cols))
    print(f"{label:{w}s}{n:>3d}{cells}")
