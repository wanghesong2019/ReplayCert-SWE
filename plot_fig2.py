#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fig 2: methodological pitfalls — (a) difficulty stratification (split-seed vs naive),
(b) first-edit-diff outcome-proxy (sign flip when timeout samples removed)."""
import json
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "/root/failure-replay"
RES = f"{OUT}/killtest_v2"

# ---- action classification (same as stage2b_traj_features) ----
FILE_RE = re.compile(r"[\w./-]+\.py")
PYWRITE = re.compile(r"python3?\s+-c.*(?:open\(|write\(|replace\(|\.write\b|sub\()", re.S)
PYINSPECT = re.compile(r"python3?\s+-c")
EDIT_CORE = re.compile(r"cat\s*<<|sed\s+-i|\btee\b|git\s+apply|\bpatch\b|>\s*[\w./-]*\.py")
TEST_RE = re.compile(r"pytest|python\s+-m\s+unittest|\btox\b")
VIEW_RE = re.compile(r"\b(cat|head|tail|sed\s+-n|\bnl\b|\bless\b)\b")
SEARCH_RE = re.compile(r"\b(grep|\brg\b|\bfind\b)\b")


def classify(cmd):
    c = (cmd or "").strip()
    if PYWRITE.search(c):
        return "EDIT"
    if PYINSPECT.search(c):
        return "VIEW"
    if EDIT_CORE.search(c):
        return "EDIT"
    if TEST_RE.search(c):
        return "TEST"
    if VIEW_RE.search(c):
        return "VIEW"
    if SEARCH_RE.search(c):
        return "SEARCH"
    return "OTHER"


def commands(traj):
    cmds = []
    if not traj:
        return cmds
    for m in traj:
        if m.get("role") == "assistant":
            for a in (m.get("extra") or {}).get("actions") or []:
                c = (a.get("command") or "").strip()
                if c:
                    cmds.append(c)
    return cmds


def first_edit_step(cmds):
    for i, c in enumerate(cmds):
        if classify(c) == "EDIT":
            return i + 1
    return len(cmds) + 1


# ---- load data for panel (b) ----
traj = {}
for l in open(f"{RES}/arms_traj.jsonl", encoding="utf-8"):
    r = json.loads(l)
    traj[(r["iid"], r["arm"], r["seed"])] = commands(r.get("trajectory"))

pass2 = defaultdict(lambda: defaultdict(dict))
for l in open(f"{RES}/arms_traj_eval.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r.get("note") == "non_pytest_format_skipped":
        continue
    pass2[r["iid"]][r["arm"]][r["seed"]] = r["passed"]

EFF3 = [2, 3, 4]


def passes(arm, seeds=EFF3):
    return sum(1 for s in seeds if arm.get(s))


pairs = []
for iid in pass2:
    for j in (0, 1):
        B = pass2[iid].get("B_full_mem", {})
        Cloo = pass2[iid].get(f"C_loo_{j}", {})
        eff = passes(B) - passes(Cloo)
        fe_diffs = []
        all_edited = True
        for s in EFF3:
            cb = traj.get((iid, "B_full_mem", s))
            cc = traj.get((iid, f"C_loo_{j}", s))
            if cb is None or cc is None:
                continue
            feb = first_edit_step(cb)
            fec = first_edit_step(cc)
            fe_diffs.append(feb - fec)
            if feb == len(cb) + 1 or fec == len(cc) + 1:
                all_edited = False
        if fe_diffs:
            pairs.append((sum(fe_diffs) / len(fe_diffs), eff, all_edited))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))

# (a) difficulty stratification
ax = axes[0]
tiers = ["Easy", "Mid", "Hard"]
split_seed = [-0.067, 0.196, 0.051]
naive_hard = 0.20
x = np.arange(3)
ax.bar(x - 0.2, split_seed, width=0.4, color="tab:blue", label="Split-seed", edgecolor="black", linewidth=0.8)
ax.bar([2 + 0.2], [naive_hard], width=0.4, color="tab:red", label="Naive (hard)", edgecolor="black", linewidth=0.8)
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(tiers)
ax.set_ylabel("$B-A$ effect")
ax.set_title("(a) Difficulty stratification", fontsize=11)
ax.legend(fontsize=8)
for xi, v in zip(x, split_seed):
    ax.text(xi - 0.2, v + (0.02 if v >= 0 else -0.03), f"{v:+.3f}", ha="center", fontsize=8)
ax.text(2.2, naive_hard + 0.02, f"{naive_hard:+.2f}", ha="center", fontsize=8, color="tab:red")
ax.set_ylim(-0.15, 0.3)

# (b) first-edit-diff outcome proxy
ax = axes[1]
for all_ed, marker, color, label in [(True, "o", "tab:blue", "no timeout"),
                                     (False, "x", "tab:red", "has timeout")]:
    xs = [p[0] for p in pairs if p[2] == all_ed]
    ys = [p[1] for p in pairs if p[2] == all_ed]
    ax.scatter(xs, ys, marker=marker, color=color, s=45, alpha=0.7, label=label)
ax.axhline(0, color="gray", lw=0.6)
ax.axvline(0, color="gray", lw=0.6)
ax.set_xlabel("first-edit-diff ($B - C_{\\text{loo},j}$)")
ax.set_ylabel("eff")
ax.set_title("(b) Outcome-proxy artifact", fontsize=11)
ax.legend(fontsize=8)
ax.text(0.03, 0.95, "full r=-0.51\nexcl. timeout r=+0.29", transform=ax.transAxes,
        fontsize=8, va="top", bbox=dict(fc="white", alpha=0.7))

plt.tight_layout()
plt.savefig(f"{OUT}/fig2_pitfalls.pdf", dpi=300)
print("saved fig2_pitfalls.pdf")
