#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyze strong-model (Qwen-max) micro-probe vs 14B — v2 with Gemini's fixes.

Adds:
  * ceiling/saturation check (Qwen-max A_no_mem 3/3 = 1.0) — Gemini's 5th trap
  * symmetric S=3 vs S=3 correlation (both sides 3 seeds, no noise asymmetry)
  * conditional correlation excluding ceiling-saturated instances
  * bootstrap CI for the correlation
  * sign-flip count (instances with mixed per-seed B-A)
"""
import json
from collections import defaultdict

import numpy as np

OUT = "/root/failure-replay"
RES = f"{OUT}/killtest_v2"
EFF_SEEDS_S8 = [2, 3, 4, 5, 6, 7, 8, 9]
S3_SEEDS = [2, 3, 4]   # batch1 effect seeds for symmetric S=3 comparison


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    return cov / ((vx * vy) ** 0.5) if vx and vy else 0.0


def bootstrap_ci(xs, ys, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    xs, ys = np.array(xs), np.array(ys)
    rs = []
    for _ in range(B):
        idx = rng.integers(0, len(xs), len(xs))
        r = pearson(list(xs[idx]), list(ys[idx]))
        if r == r:  # not nan
            rs.append(r)
    rs = np.array(rs)
    return float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))


# strong eval
strong = defaultdict(lambda: defaultdict(dict))
for l in open(f"{RES}/arms_strong_eval.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r.get("note") == "non_pytest_format_skipped":
        continue
    strong[r["iid"]][r["arm"]][r["seed"]] = r["passed"]


def load_eval(f):
    d = defaultdict(lambda: defaultdict(dict))
    for l in open(f"{RES}/{f}", encoding="utf-8"):
        r = json.loads(l)
        if r.get("note") == "non_pytest_format_skipped":
            continue
        d[r["iid"]][r["arm"]][r["seed"]] = r["passed"]
    return d


b1 = load_eval("arms_eval.jsonl")
b2 = load_eval("arms_traj_eval.jsonl")


def pooled(iid, arm):
    arr = [1 if b1[iid].get(arm, {}).get(s) else 0 for s in range(5)]
    arr += [1 if b2[iid].get(arm, {}).get(s) else 0 for s in range(5)]
    return arr


rows = []
for iid in strong:
    A = strong[iid].get("A_no_mem", {})
    B = strong[iid].get("B_full_mem", {})
    per_seed = []
    for s in range(3):
        a = 1 if A.get(s) else 0
        b = 1 if B.get(s) else 0
        per_seed.append(b - a)
    str_ba3 = sum(per_seed) / 3
    str_A_sat = (sum(1 if A.get(s) else 0 for s in range(3)) == 3)  # ceiling saturated
    # 14B S=8 and S=3
    pa = pooled(iid, "A_no_mem")
    pb = pooled(iid, "B_full_mem")
    ba14_8 = (sum(pb[i] for i in EFF_SEEDS_S8) - sum(pa[i] for i in EFF_SEEDS_S8)) / 8
    ba14_3 = (sum(pb[i] for i in S3_SEEDS) - sum(pa[i] for i in S3_SEEDS)) / 3
    rows.append({"iid": iid, "per_seed": per_seed, "str_ba3": str_ba3,
                 "str_A_sat": str_A_sat, "ba14_8": ba14_8, "ba14_3": ba14_3})

n = len(rows)
print("=" * 70)
print("CHECK 0 (ceiling / saturation) — Gemini's 5th trap")
print("=" * 70)
sat = [r for r in rows if r["str_A_sat"]]
print(f"  Qwen-max A_no_mem 3/3 saturated instances = {len(sat)}/{n}")
str_A_mean = sum(sum(1 if strong[r['iid']]['A_no_mem'].get(s) else 0 for s in range(3)) / 3 for r in rows) / n
print(f"  Qwen-max A_no_mem mean pass rate = {str_A_mean:.2f}")
print(f"  (if saturated fraction high => 14B's mid-difficulty is Qwen-max's easy => B-A compressed)")

print()
print("=" * 70)
print("CHECK 1 (dispersion / sign-flip)")
print("=" * 70)
all_per_seed = [v for r in rows for v in r["per_seed"]]
sd = float(np.std(all_per_seed))
signflip = [r for r in rows if max(r["per_seed"]) > min(r["per_seed"])]
print(f"  per-seed B-A pop std = {sd:.3f}")
print(f"  instances with mixed per-seed B-A sign = {len(signflip)}/{n}")

print()
print("=" * 70)
print("CHECK 2 (model-specificity)")
print("=" * 70)
str3 = [r["str_ba3"] for r in rows]
b14_8 = [r["ba14_8"] for r in rows]
b14_3 = [r["ba14_3"] for r in rows]
r_full = pearson(str3, b14_8)
r_sym = pearson(str3, b14_3)
lo, hi = bootstrap_ci(str3, b14_8)
print(f"  Pearson(Qwen-max S=3, 14B S=8) = {r_full:+.3f}  (bootstrap 95% CI [{lo:+.3f}, {hi:+.3f}])")
print(f"  Pearson(Qwen-max S=3, 14B S=3 matched) = {r_sym:+.3f}  (symmetric noise)")

# conditional (exclude saturated)
nonsat = [r for r in rows if not r["str_A_sat"]]
if len(nonsat) >= 5:
    str3c = [r["str_ba3"] for r in nonsat]
    b14c = [r["ba14_8"] for r in nonsat]
    r_cond = pearson(str3c, b14c)
    print(f"  Pearson(excl saturated, n={len(nonsat)}) = {r_cond:+.3f}")

print()
print("=" * 70)
print("PHENOMENA (frontier drift / sign reversal)")
print("=" * 70)
# A: 14B positive (B-A>0) but Qwen-max saturated (A=1.0 -> B-A <= 0)
phenA = [r for r in rows if r["ba14_8"] > 0 and r["str_A_sat"]]
print(f"  Phenom A (14B positive but Qwen-max ceiling-saturated): {len(phenA)}/{n}")
# B: non-saturated instances with opposite sign
opp = [r for r in nonsat if (r["str_ba3"] > 0) != (r["ba14_8"] > 0)]
print(f"  Phenom B (opposite sign, non-saturated): {len(opp)}/{len(nonsat)}")

print()
print("=" * 70)
print("per-instance table")
print("=" * 70)
print(f"{'instance':26s} {'str seed B-A':16s} {'strB-A':>7s} {'14B(S8)':>7s} {'14B(S3)':>7s} {'sat':>4s}")
for r in rows:
    print(f"{r['iid'].split('__')[-1]:26s} {str(r['per_seed']):16s} {r['str_ba3']:+7.2f} "
          f"{r['ba14_8']:+7.2f} {r['ba14_3']:+7.2f} {'Y' if r['str_A_sat'] else 'N':>4s}")
