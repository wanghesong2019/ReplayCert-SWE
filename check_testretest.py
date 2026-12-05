#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test-retest reliability: old arms_eval.jsonl vs new arms_traj_eval.jsonl.

Same (iid, arm, seed) -> compare passed. Reports agreement rate, Cohen's kappa,
Pearson r, and the per-memory eff split (old 29/20/31 vs new) for cross-batch
consistency.
"""
import json
from collections import defaultdict

RES = "/root/failure-replay/killtest_v2"


def load(path):
    d = {}
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        if r.get("note") == "non_pytest_format_skipped":
            continue
        d[(r["iid"], r["arm"], r["seed"])] = r["passed"]
    return d


old = load(f"{RES}/arms_eval.jsonl")
new = load(f"{RES}/arms_traj_eval.jsonl")
common = set(old) & set(new)
print(f"old={len(old)} new={len(new)} common={len(common)}")

agree = sum(1 for k in common if old[k] == new[k])
print(f"agreement = {agree}/{len(common)} = {agree/len(common):.3f}")

# Cohen's kappa
tp = sum(1 for k in common if old[k] and new[k])
tn = sum(1 for k in common if not old[k] and not new[k])
fp = sum(1 for k in common if not old[k] and new[k])
fn = sum(1 for k in common if old[k] and not new[k])
n = len(common)
po = (tp + tn) / n
pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
kappa = (po - pe) / (1 - pe) if pe < 1 else 0.0
print(f"kappa = {kappa:.3f}  (tp={tp} tn={tn} fp={fp} fn={fn})")

# per-memory eff split (old vs new)
EFF_SEEDS = [2, 3, 4]


def eff_split(labels):
    by = defaultdict(lambda: defaultdict(dict))
    for (iid, arm, seed), passed in labels.items():
        by[iid][arm][seed] = passed
    tox = pos = inert = 0
    for iid in by:
        B = by[iid].get("B_full_mem", {})
        for j in (0, 1):
            Cloo = by[iid].get(f"C_loo_{j}", {})
            e = sum(1 for s in EFF_SEEDS if B.get(s)) - sum(1 for s in EFF_SEEDS if Cloo.get(s))
            if e < 0:
                tox += 1
            elif e > 0:
                pos += 1
            else:
                inert += 1
    return tox, pos, inert


print(f"old split (tox/pos/inert) = {eff_split(old)}")
print(f"new split (tox/pos/inert) = {eff_split(new)}")
