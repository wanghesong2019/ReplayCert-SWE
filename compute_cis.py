#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute bootstrap 95% CIs for the paper's key point estimates:
  * Cohen's kappa (test-retest, 800 run-level pairs)
  * del_ratio univariate AUC(toxic) at S=8 (80 memories)
"""
import json
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score, cohen_kappa_score

OUT = "/root/failure-replay"
RES = f"{OUT}/killtest_v2"
EFF_SEEDS_S8 = [2, 3, 4, 5, 6, 7, 8, 9]


def load_eval(f):
    d = {}
    for l in open(f"{RES}/{f}", encoding="utf-8"):
        r = json.loads(l)
        if r.get("note") == "non_pytest_format_skipped":
            continue
        d[(r["iid"], r["arm"], r["seed"])] = r["passed"]
    return d


old = load_eval("arms_eval.jsonl")
new = load_eval("arms_traj_eval.jsonl")
common = sorted(set(old) & set(new))
a = np.array([1 if old[k] else 0 for k in common])
b = np.array([1 if new[k] else 0 for k in common])

rng = np.random.default_rng(0)
kappas = []
for _ in range(2000):
    idx = rng.integers(0, len(common), len(common))
    kappas.append(cohen_kappa_score(a[idx], b[idx]))
kappas = np.array(kappas)
print(f"kappa = {cohen_kappa_score(a, b):.3f}  95% CI [{np.percentile(kappas,2.5):.3f}, {np.percentile(kappas,97.5):.3f}]")

# del_ratio AUC (S=8 toxic labels)
# rebuild eff8 per memory
mapping = json.load(open(f"{OUT}/cached_image_map.json", encoding="utf-8"))
metas = [json.loads(l) for l in open(f"{OUT}/swebench_lite.jsonl", encoding="utf-8")]
meta = {r["instance_id"]: r for r in metas}
iid_to_img = {v: k for k, v in mapping.items()}


def jaccard(a, b):
    sa, sb = set(a.lower().split()), set(b.lower().split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def retrieve(prob, repo, bank, K, exclude=None):
    scored = []
    for m in bank:
        if m["iid"] == exclude:
            continue
        sim = jaccard(prob, m["problem"])
        if m["repo"] == repo:
            sim += 0.3
        scored.append((sim, m))
    scored.sort(key=lambda x: -x[0])
    return [m for _, m in scored[:K]]


bank = [{"iid": i, "repo": meta[i]["repo"], "problem": meta[i]["problem_statement"], "patch": meta[i]["patch"]} for i in iid_to_img]


def pooled(iid, arm):
    arr = [1 if old[(iid, arm, s)] else 0 for s in range(5)]
    arr += [1 if new[(iid, arm, s)] else 0 for s in range(5)]
    return arr


feat = json.load(open(f"{OUT}/stage2a_features.json", encoding="utf-8"))
rows = feat["rows"]
delr = np.array([r["feat"]["del_ratio"] for r in rows])
eff_by_pair = []
for r in rows:
    topk = retrieve(meta[r["iid"]]["problem_statement"][:4000], meta[r["iid"]]["repo"], bank, 2, exclude=r["iid"])
    j = 0 if topk[0]["iid"] == r["mem_iid"] else 1
    B = pooled(r["iid"], "B_full_mem")
    C = pooled(r["iid"], f"C_loo_{j}")
    e = sum(B[i] for i in EFF_SEEDS_S8) - sum(C[i] for i in EFF_SEEDS_S8)
    eff_by_pair.append(e)
y_tox = np.array([1.0 if e < 0 else 0.0 for e in eff_by_pair])

aucs = []
for _ in range(2000):
    idx = rng.integers(0, len(delr), len(delr))
    if len(np.unique(y_tox[idx])) < 2:
        continue
    aucs.append(roc_auc_score(y_tox[idx], delr[idx]))
aucs = np.array(aucs)
print(f"del_ratio AUC(toxic) = {roc_auc_score(y_tox, delr):.3f}  95% CI [{np.percentile(aucs,2.5):.3f}, {np.percentile(aucs,97.5):.3f}]")
