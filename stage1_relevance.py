#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1: does retrieval similarity predict true execution causal utility?

Correlate Jaccard similarity (the retrieval score) against the LOO causal effect
(B - C_loo_j, on effect seeds 2,3,4) for each (task, memory) pair. Low/negative
correlation => surrogate attribution (similarity) cannot predict execution toxicity.
"""
import json
from collections import defaultdict

OUT = "/root/failure-replay"

mapping = json.load(open(f"{OUT}/cached_image_map.json", encoding="utf-8"))
metas = [json.loads(l) for l in open(f"{OUT}/swebench_lite.jsonl", encoding="utf-8")]
meta = {r["instance_id"]: r for r in metas}
iid_to_img = {v: k for k, v in mapping.items()}

PROB_MAX_CHARS = 4000
PYTEST_REPOS = {
    "astropy/astropy", "scikit-learn/scikit-learn", "matplotlib/matplotlib",
    "pytest-dev/pytest", "sphinx-doc/sphinx", "pydata/xarray",
    "mwaskom/seaborn", "pallets/flask", "psf/requests", "pylint-dev/pylint",
}


def jaccard(a, b):
    sa, sb = set(a.lower().split()), set(b.lower().split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def retrieve(test_problem, test_repo, bank, K, exclude=None):
    scored = []
    for m in bank:
        if m["iid"] == exclude:
            continue
        sim = jaccard(test_problem, m["problem"])
        if m["repo"] == test_repo:
            sim += 0.3
        scored.append((sim, m))
    scored.sort(key=lambda x: -x[0])
    return [(sim, m["iid"]) for sim, m in scored[:K]]


bank = [{"iid": i, "repo": meta[i]["repo"],
         "problem": meta[i]["problem_statement"],
         "patch": meta[i]["patch"]} for i in iid_to_img]

# causal labels from arms_eval
eval_rows = [json.loads(l) for l in open(f"{OUT}/killtest_v2/arms_eval.jsonl", encoding="utf-8")]
by = defaultdict(lambda: defaultdict(dict))
for r in eval_rows:
    if r.get("note") == "non_pytest_format_skipped":
        continue
    by[r["iid"]][r["arm"]][r["seed"]] = r["passed"]

EFF_SEEDS = [2, 3, 4]


def passes(arm, seeds):
    return sum(1 for s in seeds if arm.get(s))


pairs = []  # (iid, mem_iid, jaccard_sim, causal_effect_B_minus_Cloo)
for iid in by:
    repo = meta[iid]["repo"]
    if repo not in PYTEST_REPOS:
        continue
    prob = meta[iid]["problem_statement"][:PROB_MAX_CHARS]
    topk = retrieve(prob, repo, bank, 2, exclude=iid)  # [X, Y]
    A = by[iid].get("A_no_mem", {})
    B = by[iid].get("B_full_mem", {})
    C0 = by[iid].get("C_loo_0", {})  # drop mem0=X -> [Y]
    C1 = by[iid].get("C_loo_1", {})  # drop mem1=Y -> [X]
    b = passes(B, EFF_SEEDS)
    # mem0 = X (topk[0]), effect = B - C_loo_0
    # mem1 = Y (topk[1]), effect = B - C_loo_1
    for k, (sim, mem_iid) in enumerate(topk):
        Cloo = C0 if k == 0 else C1
        eff = b - passes(Cloo, EFF_SEEDS)  # >0 positive, <0 poison
        pairs.append((iid, mem_iid, sim, eff))

# correlation (Pearson + Spearman)
def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    return cov / ((vx * vy) ** 0.5) if vx and vy else 0.0


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0] * len(v)
        for i, idx in enumerate(order):
            r[idx] = i
        return r
    return pearson(rank(xs), rank(ys))


sims = [p[2] for p in pairs]
effs = [p[3] for p in pairs]

print(f"total (task, memory) pairs: {len(pairs)}")
print(f"Pearson(sim, effect) = {pearson(sims, effs):+.3f}")
print(f"Spearman(sim, effect) = {spearman(sims, effs):+.3f}")

# breakdown: among HIGH-similarity memories, how many are toxic?
print("\n=== similarity vs effect table (sorted by sim desc) ===")
print("%-40s %-40s %6s %6s" % ("task", "memory", "sim", "B-Cloo"))
for iid, mem, sim, eff in sorted(pairs, key=lambda x: -x[2]):
    print("%-40s %-40s %6.3f %+6d" % (iid.split("__")[-1], mem.split("__")[-1], sim, eff))

# key stat: among the TOP (highest-sim) half, how many are toxic (eff<0)?
pairs_sorted = sorted(pairs, key=lambda x: -x[2])
top_half = pairs_sorted[:len(pairs_sorted) // 2]
top_toxic = sum(1 for p in top_half if p[3] < 0)
top_pos = sum(1 for p in top_half if p[3] > 0)
print(f"\n=== among HIGHEST-similarity half (n={len(top_half)}) ===")
print(f"toxic (eff<0): {top_toxic}, positive (eff>0): {top_pos}, inert: {len(top_half)-top_toxic-top_pos}")
