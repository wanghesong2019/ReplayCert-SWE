#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Check whether del_ratio's toxicity signal is confounded by short-patch
quantization (Gemini's flag): single-line replacements have del_ratio exactly
0.5 (1 add + 1 del) or 1.0 (pure del), mixing "large destructive edit" with
"tiny 1-to-1 swap" in the high-del_ratio bucket.

Loads stage2a_features.json (80 pairs: eff, del_ratio, mem_added, mem_del).
"""
import json
import math

import numpy as np
from sklearn.linear_model import LogisticRegression

feat = json.load(open("/root/failure-replay/stage2a_features.json", encoding="utf-8"))
rows = feat["rows"]
effs = [r["eff"] for r in rows]
delr = [r["feat"]["del_ratio"] for r in rows]
add = [r["feat"]["mem_added"] for r in rows]
dele = [r["feat"]["mem_del"] for r in rows]
total = [a + d for a, d in zip(add, dele)]
toxic = [1 if e < 0 else 0 for e in effs]
pos = [1 if e > 0 else 0 for e in effs]

print(f"n={len(rows)}  toxic={sum(toxic)}  pos={sum(pos)}")

# 1. del_ratio quantization profile
n_half = sum(1 for x in delr if abs(x - 0.5) < 1e-6)
n_one = sum(1 for x in delr if abs(x - 1.0) < 1e-6)
print(f"del_ratio==0.5 (1add+1del): {n_half},  del_ratio==1.0 (pure del): {n_one}")

# 2. short-patch vs long-patch toxic rate
short = [i for i in range(len(total)) if total[i] <= 4]
long = [i for i in range(len(total)) if total[i] > 4]
for name, idx in [("short(<=4)", short), ("long(>4)", long)]:
    t = sum(toxic[i] for i in idx)
    p = sum(pos[i] for i in idx)
    print(f"  {name:12s} n={len(idx):2d}  toxic={t} ({t/len(idx):.2f})  pos={p} ({p/len(idx):.2f})")

# 3. toxic rate by del_ratio bucket, stratified by short/long
print("\n=== toxic rate: del_ratio bucket x patch size ===")
bounds = [(-1e-9, 0), (0, 0.2), (0.2, 0.5), (0.5, 1.1)]
for name, idx in [("SHORT", short), ("LONG", long)]:
    line = f"  {name}:"
    for lo, hi in bounds:
        sub = [i for i in idx if lo < delr[i] <= hi]
        if sub:
            t = sum(toxic[i] for i in sub)
            line += f"  ({lo:.1g},{hi:.1g}] n={len(sub)} tox={t/len(sub):.2f}"
    print(line)

# 4. controlled logistic regression: Toxic ~ del_ratio + log(total) + I(short)
X_uni = np.array(delr).reshape(-1, 1)
X_ctrl = np.column_stack([
    delr,
    [math.log(1 + t) for t in total],
    [1.0 if t <= 4 else 0.0 for t in total],
])
m_uni = LogisticRegression(max_iter=2000).fit(X_uni, toxic)
m_ctrl = LogisticRegression(max_iter=2000).fit(X_ctrl, toxic)
print("\n=== logistic coefficients (toxic) ===")
print(f"  univariate del_ratio:           {m_uni.coef_[0][0]:+.3f}")
print(f"  controlled [del_ratio, logtot, I_short]: {m_ctrl.coef_[0][0]:+.3f} {m_ctrl.coef_[0][1]:+.3f} {m_ctrl.coef_[0][2]:+.3f}")


# 5. permutation p-value for del_ratio coefficient (controlled model)
def coef_delr(X, y):
    m = LogisticRegression(max_iter=2000).fit(X, y)
    return m.coef_[0][0]

obs = coef_delr(X_ctrl, toxic)
rng = np.random.default_rng(0)
perm = []
for _ in range(2000):
    yp = np.random.permutation(toxic)
    perm.append(coef_delr(X_ctrl, yp))
perm = np.array(perm)
p = (np.abs(perm) >= abs(obs)).mean()
print(f"\ncontrolled del_ratio coef={obs:+.3f}  permutation p={p:.3f} (two-sided)")
