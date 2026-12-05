#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fig 1: overview — (a) heterogeneous effects, (b) surrogates ~0, (c) gating ceiling ~0."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))

# (a) effect distribution (S=8)
ax = axes[0]
labels = ["Positive", "Toxic", "Inert"]
vals = [38, 22, 20]
colors = ["tab:green", "tab:red", "tab:gray"]
bars = ax.bar(labels, vals, color=colors, edgecolor="black", linewidth=0.8)
ax.set_ylabel("# memories (S=8)")
ax.set_title("(a) Heterogeneous effects", fontsize=11)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.5, str(v), ha="center", fontsize=10)
ax.set_ylim(0, 45)

# (b) surrogate correlations
ax = axes[1]
names = ["Jaccard", "14B\nforced", "Qwen-max\nforced", "Qwen-max\nrating", "Step-1\nhijack"]
vals = [-0.058, -0.178, 0.000, -0.121, -0.017]
bars = ax.bar(names, vals, color="tab:blue", edgecolor="black", linewidth=0.8, alpha=0.85)
ax.axhline(0, color="black", lw=0.8)
ax.set_ylabel("Pearson $r$ with true effect")
ax.set_title("(b) Surrogates $\\approx$ 0", fontsize=11)
ax.set_ylim(-0.3, 0.3)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + (0.02 if v >= 0 else -0.02),
            f"{v:+.2f}", ha="center", fontsize=8)

# (c) gating ceiling
ax = axes[2]
names = ["No\nmem", "Full\nmem", "Ex-post\nmax", "LOSO\nper-mem", "LOSO\nbest-arm"]
vals = [0.431, 0.497, 0.628, 0.478, 0.484]
colors = ["tab:gray", "tab:blue", "tab:red", "tab:green", "tab:green"]
bars = ax.bar(names, vals, color=colors, edgecolor="black", linewidth=0.8, alpha=0.9)
ax.axhline(0.497, color="tab:blue", ls="--", lw=1, label="inject-all")
ax.set_ylabel("Pass@1")
ax.set_title("(c) Gating ceiling $\\approx$ 0", fontsize=11)
ax.set_ylim(0, 0.75)
ax.legend(fontsize=8)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=8)

plt.tight_layout()
plt.savefig("/root/failure-replay/fig1_overview.pdf", dpi=300)
print("saved fig1_overview.pdf")
