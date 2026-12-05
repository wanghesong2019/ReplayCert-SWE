#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Appendix Figure A1: cross-model memory-effect scatter.

X = 14B bundle B-A (S=8 pooled), Y = Qwen-max bundle B-A (S=3).
Solid dots = non-saturated, hollow triangles = Qwen-max ceiling-saturated.
Annotate matplotlib-24970 / astropy-14365 / matplotlib-25332.
"""
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/root/failure-replay"
RES = f"{OUT}/killtest_v2"
EFF_SEEDS_S8 = [2, 3, 4, 5, 6, 7, 8, 9]


def load_eval(f):
    d = defaultdict(lambda: defaultdict(dict))
    for l in open(f"{RES}/{f}", encoding="utf-8"):
        r = json.loads(l)
        if r.get("note") == "non_pytest_format_skipped":
            continue
        d[r["iid"]][r["arm"]][r["seed"]] = r["passed"]
    return d


strong = load_eval("arms_strong_eval.jsonl")
b1 = load_eval("arms_eval.jsonl")
b2 = load_eval("arms_traj_eval.jsonl")


def pooled(iid, arm):
    arr = [1 if b1[iid].get(arm, {}).get(s) else 0 for s in range(5)]
    arr += [1 if b2[iid].get(arm, {}).get(s) else 0 for s in range(5)]
    return arr


pts_sat, pts_nonsat = [], []
labels = {"matplotlib__matplotlib-24970": "matplotlib-24970",
          "astropy__astropy-14365": "astropy-14365",
          "matplotlib__matplotlib-25332": "matplotlib-25332"}

for iid in strong:
    A = strong[iid].get("A_no_mem", {})
    B = strong[iid].get("B_full_mem", {})
    str_ba = sum(1 if B.get(s) else 0 for s in range(3)) / 3 - sum(1 if A.get(s) else 0 for s in range(3)) / 3
    sat = sum(1 if A.get(s) else 0 for s in range(3)) == 3
    pa = pooled(iid, "A_no_mem")
    pb = pooled(iid, "B_full_mem")
    ba14 = (sum(pb[i] for i in EFF_SEEDS_S8) - sum(pa[i] for i in EFF_SEEDS_S8)) / 8
    (pts_sat if sat else pts_nonsat).append((ba14, str_ba, iid))

fig, ax = plt.subplots(figsize=(6, 5))
xs = [p[0] for p in pts_nonsat]
ys = [p[1] for p in pts_nonsat]
ax.scatter(xs, ys, marker="o", s=70, facecolors="tab:blue", edgecolors="black",
           linewidths=0.8, label=f"non-saturated (n={len(pts_nonsat)})", zorder=3)
xs2 = [p[0] for p in pts_sat]
ys2 = [p[1] for p in pts_sat]
ax.scatter(xs2, ys2, marker="^", s=90, facecolors="none", edgecolors="tab:red",
           linewidths=1.4, label=f"ceiling-saturated (n={len(pts_sat)})", zorder=3)

ax.axhline(0, color="gray", lw=0.8, ls="--")
ax.axvline(0, color="gray", lw=0.8, ls="--")

# annotate 3 examples
for (x, y, iid) in pts_sat + pts_nonsat:
    if iid in labels:
        dx = 0.02 if labels[iid] != "matplotlib-25332" else -0.02
        ax.annotate(labels[iid], (x, y), textcoords="offset points", xytext=(6, 6),
                    fontsize=8, color="black")

ax.set_xlabel(r"$\Delta_{\mathrm{bundle}}$ (Qwen2.5-Coder-14B, S=8)", fontsize=11)
ax.set_ylabel(r"$\Delta_{\mathrm{bundle}}$ (Qwen-max, S=3)", fontsize=11)
ax.set_title("Cross-model memory-effect alignment", fontsize=12)
ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
ax.set_xlim(-0.9, 0.9)
ax.set_ylim(-0.9, 0.9)
ax.set_aspect("equal", adjustable="box")
plt.tight_layout()
out = f"{OUT}/strong_scatter.pdf"
plt.savefig(out, dpi=300)
print(f"saved -> {out}")
