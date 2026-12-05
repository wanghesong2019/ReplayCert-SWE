#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2a: static-feature diagnosis for the zero-rollout memory gate.

Replicates the exact (task, memory) pair + LOO causal label generation from
stage1_relevance.py, then extracts static features and answers Gemini's two
questions directly with *two binary tasks* (not one continuous regression):

  Task 1  Anti-Poison Gate : Toxic (eff<0)      vs Non-Toxic (eff>=0)
  Task 2  Utility Gate     : Positive (eff>0)   vs Non-Positive (eff<=0)

Headline = leave-one-instance-out (LOO) AUROC per task/model, plus a per-feature
univariate AUROC + a bucketed non-monotonic check (linear Pearson r ~= 0 does NOT
imply no signal when the relationship is inverted-V, which Gemini flagged as the
key trap for file_overlap).
"""
import json
import re
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import roc_auc_score

OUT = "/root/failure-replay"

PROB_MAX_CHARS = 4000
PYTEST_REPOS = {
    "astropy/astropy", "scikit-learn/scikit-learn", "matplotlib/matplotlib",
    "pytest-dev/pytest", "sphinx-doc/sphinx", "pydata/xarray",
    "mwaskom/seaborn", "pallets/flask", "psf/requests", "pylint-dev/pylint",
}

# ---- parsing helpers ---------------------------------------------------------
FILE_RE = re.compile(r"[\w./-]+\.py")
DIFF_FILE_RE = re.compile(r"^diff --git a/(\S+) b/(\S+)", re.M)
DEF_RE = re.compile(r"\b(def|class)\s+(\w+)")


def test_to_src(path):
    """tests/test_foo.py -> foo.py (heuristic source-file mapping)."""
    b = path.replace("\\", "/")
    base = b.rsplit("/", 1)[-1]
    if base.startswith("test_"):
        new = base[len("test_"):]
        return (b.rsplit("/", 1)[0] + "/" + new) if "/" in b else new
    return b


def bug_files(meta):
    """Files the *test* task points at: problem-text paths + F2P/P2P (+src map)."""
    files = set(FILE_RE.findall(meta.get("problem_statement") or ""))
    for key in ("FAIL_TO_PASS", "PASS_TO_PASS"):
        for e in meta.get(key) or []:
            if "::" in e:
                files.add(e.split("::")[0])
    for f in list(files):
        files.add(test_to_src(f))
    return files


def bug_symbols(meta):
    """Symbols the test task names: def/class in text + F2P/P2P test names."""
    syms = set(n for _, n in DEF_RE.findall(meta.get("problem_statement") or ""))
    for key in ("FAIL_TO_PASS", "PASS_TO_PASS"):
        for e in meta.get(key) or []:
            fn = e.split("::")[-1]
            syms.add(fn)
            if fn.startswith("test_"):
                syms.add(fn[len("test_"):])
    return syms


def mem_files(patch):
    return set(a for a, _b in DIFF_FILE_RE.findall(patch or ""))


def mem_symbols(patch):
    return set(n for _, n in DEF_RE.findall(patch or ""))


def patch_stats(patch):
    lines = (patch or "").splitlines()
    add = sum(1 for l in lines if l.startswith("+") and not l.startswith("+++"))
    dele = sum(1 for l in lines if l.startswith("-") and not l.startswith("---"))
    return add, dele


def is_test_file(f):
    return ("/tests/" in f) or ("/test/" in f) or f.rsplit("/", 1)[-1].startswith("test_")


# ---- retrieval (same as stage1) ---------------------------------------------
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


# ---- load data ---------------------------------------------------------------
mapping = json.load(open(f"{OUT}/cached_image_map.json", encoding="utf-8"))
metas = [json.loads(l) for l in open(f"{OUT}/swebench_lite.jsonl", encoding="utf-8")]
meta = {r["instance_id"]: r for r in metas}
iid_to_img = {v: k for k, v in mapping.items()}

bank = [{"iid": i, "repo": meta[i]["repo"],
         "problem": meta[i]["problem_statement"],
         "patch": meta[i]["patch"]} for i in iid_to_img]

eval_rows = [json.loads(l) for l in open(f"{OUT}/killtest_v2/arms_eval.jsonl", encoding="utf-8")]
by = defaultdict(lambda: defaultdict(dict))
for r in eval_rows:
    if r.get("note") == "non_pytest_format_skipped":
        continue
    by[r["iid"]][r["arm"]][r["seed"]] = r["passed"]

EFF_SEEDS = [2, 3, 4]


def passes(arm, seeds):
    return sum(1 for s in seeds if arm.get(s))


# ---- build pairs + features ---------------------------------------------------
FEATURE_NAMES = [
    "jaccard", "same_repo", "file_overlap_jacc", "file_overlap_any",
    "sym_overlap_jacc", "sym_overlap_any", "same_file_diff_sym",
    "mem_num_files", "mem_patch_len", "mem_added", "mem_del", "del_ratio",
    "touches_test", "test_num_files",
    "same_repo_x_file", "cross_repo_x_file",
]

rows = []   # dict per pair: iid, mem_iid, eff, feat dict
for iid in by:
    repo = meta[iid]["repo"]
    if repo not in PYTEST_REPOS:
        continue
    prob = meta[iid]["problem_statement"][:PROB_MAX_CHARS]
    topk = retrieve(prob, repo, bank, 2, exclude=iid)
    B = by[iid].get("B_full_mem", {})
    C0 = by[iid].get("C_loo_0", {})
    C1 = by[iid].get("C_loo_1", {})
    b = passes(B, EFF_SEEDS)
    tmeta = meta[iid]
    bf = bug_files(tmeta)
    bs = bug_symbols(tmeta)
    for k, (sim, mem_iid) in enumerate(topk):
        Cloo = C0 if k == 0 else C1
        eff = b - passes(Cloo, EFF_SEEDS)
        mmeta = meta[mem_iid]
        mpatch = mmeta.get("patch") or ""
        mf = mem_files(mpatch)
        ms = mem_symbols(mpatch)
        file_inter = len(bf & mf)
        file_union = len(bf | mf)
        sym_inter = len(bs & ms)
        sym_union = len(bs | ms)
        same_repo = 1.0 if (repo == mmeta["repo"]) else 0.0
        fj = file_inter / file_union if file_union else 0.0
        sj = sym_inter / sym_union if sym_union else 0.0
        add, dele = patch_stats(mpatch)
        rows.append({
            "iid": iid, "mem_iid": mem_iid, "eff": eff, "sim": sim,
            "feat": {
                "jaccard": sim,
                "same_repo": same_repo,
                "file_overlap_jacc": fj,
                "file_overlap_any": 1.0 if file_inter > 0 else 0.0,
                "sym_overlap_jacc": sj,
                "sym_overlap_any": 1.0 if sym_inter > 0 else 0.0,
                "same_file_diff_sym": 1.0 if (file_inter > 0 and sym_inter == 0) else 0.0,
                "mem_num_files": float(len(mf)),
                "mem_patch_len": float(len(mpatch)),
                "mem_added": float(add),
                "mem_del": float(dele),
                "del_ratio": dele / (add + dele) if (add + dele) else 0.0,
                "touches_test": 1.0 if any(is_test_file(f) for f in mf) else 0.0,
                "test_num_files": float(len(bf)),
                "same_repo_x_file": same_repo * fj,
                "cross_repo_x_file": (1.0 - same_repo) * fj,
            },
        })

n = len(rows)
print(f"pairs = {n}")
effs = [r["eff"] for r in rows]
print(f"label dist: toxic(eff<0)={sum(1 for e in effs if e<0)} "
      f"positive(eff>0)={sum(1 for e in effs if e>0)} "
      f"inert(eff==0)={sum(1 for e in effs if e==0)}")

X = np.array([[r["feat"][f] for f in FEATURE_NAMES] for r in rows], dtype=float)
y_toxic = np.array([1.0 if e < 0 else 0.0 for e in effs])
y_pos = np.array([1.0 if e > 0 else 0.0 for e in effs])
groups = np.array([r["iid"] for r in rows])

# save feature matrix for WS-B/WS-C reuse
json.dump({
    "feature_names": FEATURE_NAMES,
    "rows": [{"iid": r["iid"], "mem_iid": r["mem_iid"], "eff": r["eff"],
              "sim": r["sim"], "feat": r["feat"]} for r in rows],
}, open(f"{OUT}/stage2a_features.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("feature matrix -> stage2a_features.json\n")


def rcorr(xs, ys):
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    if xs.std() == 0 or ys.std() == 0:
        return 0.0
    return float(np.corrcoef(xs, ys)[0, 1])


def univar_auc(xs, ys):
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    if len(np.unique(ys)) < 2 or xs.std() == 0:
        return float("nan")
    return float(roc_auc_score(ys, xs))


# ---- per-feature univariate signal + point-biserial --------------------------
print("=== per-feature signal (two tasks) ===")
print(f"{'feature':22s} {'biser_t':>8s} {'auc_t':>6s} {'biser_p':>8s} {'auc_p':>6s}")
for f in FEATURE_NAMES:
    x = X[:, FEATURE_NAMES.index(f)]
    bt = rcorr(x, y_toxic); bp = rcorr(x, y_pos)
    at = univar_auc(x, y_toxic); ap = univar_auc(x, y_pos)
    print(f"{f:22s} {bt:+8.3f} {at:6.2f} {bp:+8.3f} {ap:6.2f}")

# ---- non-monotonic check: toxic rate by file_overlap bucket ------------------
print("\n=== non-monotonic check: toxic rate by feature bucket ===")
for f, thr in [("file_overlap_jacc", [0, 0.01, 0.5]), ("sym_overlap_jacc", [0, 0.01, 0.5]),
               ("same_file_diff_sym", [0.5]), ("del_ratio", [0, 0.2, 0.5])]:
    x = X[:, FEATURE_NAMES.index(f)]
    print(f"--- {f} ---")
    buckets = []
    bounds = [-1e9] + thr + [1e9]
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        idx = [i for i in range(n) if lo < x[i] <= hi]
        if idx:
            tox = sum(1 for i in idx if y_toxic[i])
            pos = sum(1 for i in idx if y_pos[i])
            buckets.append(f"({lo:.2g},{hi:.2g}] n={len(idx)} toxic={tox} pos={pos} "
                           f"tox_rate={tox/len(idx):.2f}")
    print("   " + " | ".join(buckets))


# ---- LOO-CV two binary tasks -------------------------------------------------
def loo_auc(X, y, groups, model):
    logo = LeaveOneGroupOut()
    preds = np.zeros(len(y))
    for tr, te in logo.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            preds[te] = y[tr].mean()
            continue
        m = model()
        m.fit(X[tr], y[tr])
        try:
            preds[te] = m.predict_proba(X[te])[:, 1]
        except Exception:  # noqa: BLE001
            preds[te] = m.predict(X[te])
    return preds


def bootstrap_auc_ci(y, preds, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(B):
        idx = rng.integers(0, len(y), len(y))
        yy, pp = y[idx], preds[idx]
        if len(np.unique(yy)) < 2:
            continue
        aucs.append(roc_auc_score(yy, pp))
    aucs = np.array(aucs)
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def report_task(name, y):
    print(f"\n===== {name} (n_pos={int(y.sum())}/{len(y)}) =====")
    for mname, mk in [
        ("LogReg(balanced)", lambda: LogisticRegression(max_iter=2000, class_weight="balanced")),
        ("RandomForest(d3)", lambda: RandomForestClassifier(n_estimators=400, max_depth=3,
                                                            min_samples_leaf=5,
                                                            class_weight="balanced",
                                                            random_state=0)),
        ("GradBoost(d2)", lambda: GradientBoostingClassifier(n_estimators=120, max_depth=2,
                                                             min_samples_leaf=5, random_state=0)),
    ]:
        p = loo_auc(X, y, groups, mk)
        auc = roc_auc_score(y, p)
        lo, hi = bootstrap_auc_ci(y, p)
        print(f"  {mname:18s} LOO-AUROC = {auc:.3f}  (95% CI {lo:.3f}..{hi:.3f})")


report_task("Task1 Anti-Poison (Toxic vs Non-Toxic)", y_toxic)
report_task("Task2 Utility (Positive vs Non-Positive)", y_pos)

# ---- dump pair table for eyeballing ------------------------------------------
with open(f"{OUT}/stage2a_pairs.csv", "w", encoding="utf-8") as fh:
    hdr = "iid,mem_iid,eff," + ",".join(FEATURE_NAMES)
    fh.write(hdr + "\n")
    for r in rows:
        fh.write(f"{r['iid']},{r['mem_iid']},{r['eff']}," +
                 ",".join(f"{r['feat'][f]:.4g}" for f in FEATURE_NAMES) + "\n")
print("\npair table -> stage2a_pairs.csv")
