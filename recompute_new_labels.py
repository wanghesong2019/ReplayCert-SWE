#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Recompute ALL Stage-1/2a/2c correlations on the FRESH arms_traj labels
(Gemini: single source of truth). Feature matrices are label-independent; only
the eff labels are swapped.

Verifies 3 premises: (1) 3-class split still holds; (2) Jaccard/Qwen-max/14B-judge
corr still ~0; (3) del_ratio permutation p still significant.
"""
import json
import math
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import roc_auc_score

OUT = "/root/failure-replay"
RES = f"{OUT}/killtest_v2"
EFF_SEEDS = [2, 3, 4]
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
    return [m for _, m in scored[:K]]


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    return cov / ((vx * vy) ** 0.5) if vx and vy else 0.0


# ---- load meta + new labels --------------------------------------------------
mapping = json.load(open(f"{OUT}/cached_image_map.json", encoding="utf-8"))
metas = [json.loads(l) for l in open(f"{OUT}/swebench_lite.jsonl", encoding="utf-8")]
meta = {r["instance_id"]: r for r in metas}
iid_to_img = {v: k for k, v in mapping.items()}
bank = [{"iid": i, "repo": meta[i]["repo"], "problem": meta[i]["problem_statement"],
         "patch": meta[i]["patch"]} for i in iid_to_img]

new_by = defaultdict(lambda: defaultdict(dict))
for l in open(f"{RES}/arms_traj_eval.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r.get("note") == "non_pytest_format_skipped":
        continue
    new_by[r["iid"]][r["arm"]][r["seed"]] = r["passed"]


def passes(arm, seeds):
    return sum(1 for s in seeds if arm.get(s))


# ---- build new per-memory eff (both mem_iid and mem_idx) ---------------------
eff_memiid = {}
eff_memidx = {}
for iid in new_by:
    if meta[iid]["repo"] not in PYTEST_REPOS:
        continue
    topk = retrieve(meta[iid]["problem_statement"][:PROB_MAX_CHARS], meta[iid]["repo"], bank, 2, exclude=iid)
    B = new_by[iid].get("B_full_mem", {})
    for j in range(2):
        Cloo = new_by[iid].get(f"C_loo_{j}", {})
        e = passes(B, EFF_SEEDS) - passes(Cloo, EFF_SEEDS)
        eff_memiid[(iid, topk[j]["iid"])] = e
        eff_memidx[(iid, j)] = e

print("=== new 3-class split ===")
vals = list(eff_memiid.values())
print(f"  toxic={sum(1 for e in vals if e<0)} positive={sum(1 for e in vals if e>0)} inert={sum(1 for e in vals if e==0)}")


# ---- premise 2: surrogates still ~0 ------------------------------------------
def correlate_by_memiid(feat_path, feat_key, name):
    data = json.load(open(feat_path, encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("rows", [])
    xs, ys = [], []
    for r in data:
        v = r.get(feat_key)
        if v is None:
            continue
        e = eff_memiid.get((r["iid"], r["mem_iid"]))
        if e is None:
            continue
        xs.append(v)
        ys.append(e)
    print(f"  {name:24s} Pearson={pearson(xs, ys):+.3f}  (n={len(xs)})")


print("\n=== premise 2: surrogates vs NEW eff ===")
correlate_by_memiid(f"{OUT}/stage2a_features.json", "sim", "Jaccard sim")
for path, key, name in [
    (f"{OUT}/stage1_judge_forced.json", "binary", "14B forced binary"),
    (f"{OUT}/stage1_judge_qwenmax.json", "binary", "Qwen-max forced"),
    (f"{OUT}/stage1_judge_qwenmax_rating.json", "score", "Qwen-max rating"),
]:
    data = json.load(open(path, encoding="utf-8"))
    xs, ys = [], []
    for r in data:
        v = r.get(key)
        if v is None:
            continue
        e = eff_memiid.get((r["iid"], r["mem_iid"]))
        if e is None:
            continue
        xs.append(v)
        ys.append(e)
    print(f"  {name:24s} Pearson={pearson(xs, ys):+.3f}  (n={len(xs)})")

# step-1 hijack (mem_idx)
hj = json.load(open(f"{OUT}/stage2c_hijack.json", encoding="utf-8"))["rows"]
xs, ys = [], []
for r in hj:
    e = eff_memidx.get((r["iid"], r["mem_idx"]))
    if e is None or r.get("hijack_exact") is None:
        continue
    xs.append(r["hijack_exact"])
    ys.append(e)
print(f"  {'Step-1 hijack':24s} Pearson={pearson(xs, ys):+.3f}  (n={len(xs)})")


# ---- premise 3: del_ratio still significant + Anti-Poison AUROC --------------
print("\n=== premise 3: del_ratio (static) on NEW labels ===")
f = json.load(open(f"{OUT}/stage2a_features.json", encoding="utf-8"))
rows = f["rows"]
feat_names = f["feature_names"]
X = np.array([[r["feat"][fn] for fn in feat_names] for r in rows], dtype=float)
new_eff = [eff_memiid.get((r["iid"], r["mem_iid"]), 0) for r in rows]
y_toxic = np.array([1.0 if e < 0 else 0.0 for e in new_eff])
y_pos = np.array([1.0 if e > 0 else 0.0 for e in new_eff])
groups = np.array([r["iid"] for r in rows])

# del_ratio permutation (controlled by log(total)+I(short))
delr = X[:, feat_names.index("del_ratio")]
total = X[:, feat_names.index("mem_added")] + X[:, feat_names.index("mem_del")]
Xc = np.column_stack([delr, np.log1p(total), (total <= 4).astype(float)])


def coef0(Xx, yy):
    m = LogisticRegression(max_iter=2000).fit(Xx, yy)
    return m.coef_[0][0]


obs = coef0(Xc, y_toxic)
rng = np.random.default_rng(0)
perm = [coef0(Xc, np.random.permutation(y_toxic)) for _ in range(2000)]
perm = np.array(perm)
p = (np.abs(perm) >= abs(obs)).mean()
print(f"  controlled del_ratio coef={obs:+.3f}  permutation p={p:.3f}")

# univariate del_ratio AUROC (toxic)
auc_t = roc_auc_score(y_toxic, delr)
print(f"  del_ratio univariate AUROC(toxic) = {auc_t:.3f}")

# RF Anti-Poison + Utility LOO (repo-grouped not yet; use instance-grouped for parity)
logo = LeaveOneGroupOut()


def loo_auc(model_fn):
    preds = np.zeros(len(y_toxic))
    for tr, te in logo.split(X, y_toxic, groups):
        if len(np.unique(y_toxic[tr])) < 2:
            preds[te] = y_toxic[tr].mean()
            continue
        m = model_fn()
        m.fit(X[tr], y_toxic[tr])
        try:
            preds[te] = m.predict_proba(X[te])[:, 1]
        except Exception:
            preds[te] = m.predict(X[te])
    return roc_auc_score(y_toxic, preds)


auc_rf = loo_auc(lambda: RandomForestClassifier(n_estimators=400, max_depth=3, min_samples_leaf=5,
                                                class_weight="balanced", random_state=0))
print(f"  RF Anti-Poison LOO-AUROC (new labels) = {auc_rf:.3f}  (old was 0.730)")

# Utility (positive) RF — static was dead on old labels
def loo_auc_pos(model_fn):
    preds = np.zeros(len(y_pos))
    for tr, te in logo.split(X, y_pos, groups):
        if len(np.unique(y_pos[tr])) < 2:
            preds[te] = y_pos[tr].mean()
            continue
        m = model_fn()
        m.fit(X[tr], y_pos[tr])
        try:
            preds[te] = m.predict_proba(X[te])[:, 1]
        except Exception:
            preds[te] = m.predict(X[te])
    return roc_auc_score(y_pos, preds)


auc_pos_rf = loo_auc_pos(lambda: RandomForestClassifier(n_estimators=400, max_depth=3, min_samples_leaf=5,
                                                        class_weight="balanced", random_state=0))
print(f"  RF Utility LOO-AUROC (new labels) = {auc_pos_rf:.3f}  (old was 0.448)")
