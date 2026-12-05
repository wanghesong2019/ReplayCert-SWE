#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gemini_verify v2 — fixes per Gemini's re-audit:
  * classify(): `>` redirect now only counts `> *.py` (not `> test.log`/`/dev/null`)
  * Check 2: dedup eff8 (real split 22/38/20) + CLUSTERED (instance-level) permutation
  * Check 3: LOSO Per-Memory Oracle + LOSO Instance Best-Arm Oracle (unbiased)
"""
import json
import re
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

OUT = "/root/failure-replay"
RES = f"{OUT}/killtest_v2"
EFF_SEEDS_S8 = [2, 3, 4, 5, 6, 7, 8, 9]
PYTEST_REPOS = {
    "astropy/astropy", "scikit-learn/scikit-learn", "matplotlib/matplotlib",
    "pytest-dev/pytest", "sphinx-doc/sphinx", "pydata/xarray",
    "mwaskom/seaborn", "pallets/flask", "psf/requests", "pylint-dev/pylint",
}

FILE_RE = re.compile(r"[\w./-]+\.py")
PYWRITE = re.compile(r"python3?\s+-c.*(?:open\(|write\(|replace\(|\.write\b|sub\()", re.S)
PYINSPECT = re.compile(r"python3?\s+-c")
# FIX: `> path` only when redirecting to a .py file (not test.log / /dev/null)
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


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    return cov / ((vx * vy) ** 0.5) if vx and vy else 0.0


mapping = json.load(open(f"{OUT}/cached_image_map.json", encoding="utf-8"))
metas = [json.loads(l) for l in open(f"{OUT}/swebench_lite.jsonl", encoding="utf-8")]
META = {r["instance_id"]: r for r in metas}
META_REPO = {r["instance_id"]: r["repo"] for r in metas}
iid_to_img = {v: k for k, v in mapping.items()}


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


bank = [{"iid": i, "repo": META[i]["repo"], "problem": META[i]["problem_statement"],
         "patch": META[i]["patch"]} for i in iid_to_img]


def repo_of(iid):
    return META_REPO[iid]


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

pass1 = defaultdict(lambda: defaultdict(dict))
for l in open(f"{RES}/arms_eval.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r.get("note") == "non_pytest_format_skipped":
        continue
    pass1[r["iid"]][r["arm"]][r["seed"]] = r["passed"]

EFF3 = [2, 3, 4]


def passes3(arm, seeds=EFF3):
    return sum(1 for s in seeds if arm.get(s))


def pooled_pass(iid, arm):
    arr = []
    for s in range(5):
        arr.append(1 if pass1[iid].get(arm, {}).get(s) else 0)
    for s in range(5):
        arr.append(1 if pass2[iid].get(arm, {}).get(s) else 0)
    return arr


# ==============================================================================
# CHECK 1 (with fixed classify)
# ==============================================================================
print("CHECK 1 (fixed redirect regex)")
xs, ys = [], []
for iid in pass2:
    if repo_of(iid) not in PYTEST_REPOS:
        continue
    for s in range(5):
        cmds = traj.get((iid, "A_no_mem", s))
        p = pass2[iid].get("A_no_mem", {}).get(s)
        if cmds is None or p is None:
            continue
        xs.append(first_edit_step(cmds))
        ys.append(1.0 if p else 0.0)
print(f"  1a. Corr(first_edit_step, Pass) in A_no_mem = {pearson(xs, ys):+.3f}  (n={len(xs)})")

pairs = []
for iid in pass2:
    if repo_of(iid) not in PYTEST_REPOS:
        continue
    for j in (0, 1):
        B = pass2[iid].get("B_full_mem", {})
        Cloo = pass2[iid].get(f"C_loo_{j}", {})
        eff = passes3(B) - passes3(Cloo)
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
        if not fe_diffs:
            continue
        pairs.append({"fd": sum(fe_diffs) / len(fe_diffs), "eff": eff, "all_edited": all_edited})

fd_all = [p["fd"] for p in pairs]
eff_all = [p["eff"] for p in pairs]
print(f"  1b. Corr(first_edit_diff, eff) full = {pearson(fd_all, eff_all):+.3f}  (n={len(pairs)})")
edited = [p for p in pairs if p["all_edited"]]
fd_e = [p["fd"] for p in edited]
eff_e = [p["eff"] for p in edited]
print(f"  1b'. excl never-edited = {pearson(fd_e, eff_e):+.3f}  (n={len(edited)})")

# ==============================================================================
# CHECK 2: dedup + clustered permutation
# ==============================================================================
print()
print("CHECK 2 (dedup + clustered permutation)")
eff8 = {}
for iid in pass2:
    if repo_of(iid) not in PYTEST_REPOS:
        continue
    topk = retrieve(META[iid]["problem_statement"][:4000], repo_of(iid), bank, 2, exclude=iid)
    B = pooled_pass(iid, "B_full_mem")
    for j in range(2):
        C = pooled_pass(iid, f"C_loo_{j}")
        e = sum(B[i] for i in EFF_SEEDS_S8) - sum(C[i] for i in EFF_SEEDS_S8)
        eff8[(iid, j)] = e

unique_iids = sorted(iid for iid in pass2 if repo_of(iid) in PYTEST_REPOS)
split = defaultdict(int)
for iid in unique_iids:
    for j in (0, 1):
        e = eff8[(iid, j)]
        split["toxic" if e < 0 else ("pos" if e > 0 else "inert")] += 1
print(f"  S=8 split (dedup): toxic={split['toxic']} pos={split['pos']} inert={split['inert']}")

feat = json.load(open(f"{OUT}/stage2a_features.json", encoding="utf-8"))
rows = feat["rows"]
delr = [r["feat"]["del_ratio"] for r in rows]
total = [r["feat"]["mem_added"] + r["feat"]["mem_del"] for r in rows]
eff_by_pair = []
for r in rows:
    topk = retrieve(META[r["iid"]]["problem_statement"][:4000], repo_of(r["iid"]), bank, 2, exclude=r["iid"])
    j = 0 if topk[0]["iid"] == r["mem_iid"] else 1
    eff_by_pair.append(eff8[(r["iid"], j)])

y_tox8 = [1.0 if e < 0 else 0.0 for e in eff_by_pair]
auc8 = roc_auc_score(y_tox8, delr) if len(set(y_tox8)) > 1 else float("nan")
print(f"  del_ratio AUROC(toxic) at S=8 = {auc8:.3f}")

Xc = np.column_stack([delr, np.log1p(total), [1.0 if t <= 4 else 0.0 for t in total]])


def coef0(Xx, yy):
    return LogisticRegression(max_iter=2000).fit(Xx, yy).coef_[0][0]


obs = coef0(Xc, y_tox8)
# CLUSTERED permutation: permute the 40 instance blocks (rows are iid-ordered, 2 mem each)
y_arr = np.array(y_tox8).reshape(len(unique_iids), 2)
rng = np.random.default_rng(0)
perm_coefs = []
for _ in range(2000):
    perm = rng.permutation(len(unique_iids))
    y_perm = y_arr[perm].flatten()
    perm_coefs.append(coef0(Xc, y_perm))
perm_coefs = np.array(perm_coefs)
p_clust = (np.abs(perm_coefs) >= abs(obs)).mean()
print(f"  controlled del_ratio coef at S=8 = {obs:+.3f}  clustered permutation p = {p_clust:.3f}")

# ==============================================================================
# CHECK 3: LOSO unbiased oracles
# ==============================================================================
print()
print("CHECK 3 (LOSO unbiased oracles)")
arms = ["A_no_mem", "B_full_mem", "C_loo_0", "C_loo_1"]
arm_of = {(True, True): "B_full_mem", (True, False): "C_loo_1",
          (False, True): "C_loo_0", (False, False): "A_no_mem"}

# ex-post max (the inflated 0.628) for reference
mean_pass = {a: [] for a in arms}
oracle_post = []
for iid in unique_iids:
    rates = {}
    for a in arms:
        arr = pooled_pass(iid, a)
        r = sum(arr[i] for i in EFF_SEEDS_S8) / len(EFF_SEEDS_S8)
        rates[a] = r
        mean_pass[a].append(r)
    oracle_post.append(max(rates.values()))
n_inst = len(unique_iids)
print(f"  ex-post max oracle = {sum(oracle_post)/n_inst:.3f}  (inflated, for reference)")
for a in arms:
    print(f"    {a:12s} = {sum(mean_pass[a])/n_inst:.3f}")

# LOSO per-memory oracle
def loso_per_memory():
    res = []
    for s in EFF_SEEDS_S8:
        train = [t for t in EFF_SEEDS_S8 if t != s]
        for iid in unique_iids:
            B = pooled_pass(iid, "B_full_mem")
            keep = []
            for j in (0, 1):
                C = pooled_pass(iid, f"C_loo_{j}")
                eff_est = sum(B[t] for t in train) - sum(C[t] for t in train)
                keep.append(eff_est > 0)
            arm = arm_of[(keep[0], keep[1])]
            res.append(pooled_pass(iid, arm)[s])
    return sum(res) / len(res)


def loso_best_arm():
    res = []
    for s in EFF_SEEDS_S8:
        train = [t for t in EFF_SEEDS_S8 if t != s]
        for iid in unique_iids:
            best = max(arms, key=lambda a: sum(pooled_pass(iid, a)[t] for t in train))
            res.append(pooled_pass(iid, best)[s])
    return sum(res) / len(res)


loso_pm = loso_per_memory()
loso_ba = loso_best_arm()
base_b = sum(mean_pass["B_full_mem"]) / n_inst
base_a = sum(mean_pass["A_no_mem"]) / n_inst
print(f"\n  LOSO Per-Memory Oracle    = {loso_pm:.3f}  (gain over B_full_mem {loso_pm - base_b:+.3f})")
print(f"  LOSO Instance Best-Arm    = {loso_ba:.3f}  (gain over B_full_mem {loso_ba - base_b:+.3f})")
print(f"  (ex-post max = {sum(oracle_post)/n_inst:.3f}, gain {sum(oracle_post)/n_inst - base_b:+.3f} — inflated)")
print(f"  B_full_mem={base_b:.3f}  A_no_mem={base_a:.3f}")
