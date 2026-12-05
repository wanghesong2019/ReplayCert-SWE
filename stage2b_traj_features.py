#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2b (revised per Gemini): per-memory trajectory-divergence features.

Semantic action classification (not raw-string match) so temperature-1.0
format jitter (grep -rn vs -nr, ls -l vs -la) does NOT count as divergence.
Each command -> (category, target):
  EDIT(path)   heredoc `cat <<`, `sed -i`, `tee`, `git apply`, `patch`,
               `> path` redirect, `python -c` WITH write keywords
  VIEW(path)   cat/head/tail/sed -n/nl/less, or `python -c` WITHOUT write (inspect)
  SEARCH       grep/rg/find
  TEST         pytest / python -m unittest / tox
  OTHER

Per memory M_j (B_full_mem vs C_loo_j at the SAME seed):
  first_divergence  first step where (category,target) differs (16 = never)
  n_divergence      count of divergent steps (+ length diff)
  edit_ratio_diff   EDIT fraction (first 5 steps) of B minus C_loo_j
  first_edit_diff   first-edit-step(B) - first-edit-step(C_loo_j)  (neg = earlier)
  survey_gap_diff   VIEW/SEARCH steps before first EDIT, B minus C_loo_j (neg = less survey)

Aggregated over effect seeds {2,3,4} (matching label) + all {0..4}.
"""
import json
import re
from collections import defaultdict

OUT = "/root/failure-replay"
RES = f"{OUT}/killtest_v2"

EFF_SEEDS = [2, 3, 4]
ALL_SEEDS = [0, 1, 2, 3, 4]
STEP_LIMIT = 15

FILE_RE = re.compile(r"[\w./-]+\.py")
PYWRITE = re.compile(r"python3?\s+-c.*(?:open\(|write\(|replace\(|\.write\b|sub\()", re.S)
PYINSPECT = re.compile(r"python3?\s+-c")
EDIT_CORE = re.compile(r"cat\s*<<|sed\s+-i|\btee\b|git\s+apply|\bpatch\b|>\s*\S")
TEST_RE = re.compile(r"pytest|python\s+-m\s+unittest|\btox\b")
VIEW_RE = re.compile(r"\b(cat|head|tail|sed\s+-n|\bnl\b|\bless\b)\b")
SEARCH_RE = re.compile(r"\b(grep|\brg\b|\bfind\b)\b")


def file_target(cmd):
    m = FILE_RE.search(cmd)
    return m.group(0) if m else ""


def classify(cmd):
    c = (cmd or "").strip()
    if PYWRITE.search(c):
        return ("EDIT", file_target(c))
    if PYINSPECT.search(c):          # python -c without write -> inspect
        return ("VIEW", file_target(c))
    if EDIT_CORE.search(c):
        return ("EDIT", file_target(c))
    if TEST_RE.search(c):
        return ("TEST", "")
    if VIEW_RE.search(c):
        return ("VIEW", file_target(c))
    if SEARCH_RE.search(c):
        return ("SEARCH", file_target(c) or c)
    return ("OTHER", c)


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


def tuples(cmds):
    return [classify(c) for c in cmds]


def first_divergence(ta, tb):
    n = min(len(ta), len(tb))
    for i in range(n):
        if ta[i] != tb[i]:
            return i + 1
    if len(ta) != len(tb):
        return n + 1
    return STEP_LIMIT + 1


def n_divergence(ta, tb):
    n = min(len(ta), len(tb))
    d = sum(1 for i in range(n) if ta[i] != tb[i])
    return d + abs(len(ta) - len(tb))


def edit_ratio(ta, first=5):
    sub = ta[:first]
    if not sub:
        return 0.0
    return sum(1 for (cat, _) in sub if cat == "EDIT") / len(sub)


def first_edit_step(ta):
    for i, (cat, _) in enumerate(ta):
        if cat == "EDIT":
            return i + 1
    return len(ta) + 1


def survey_gap(ta):
    n = 0
    for cat, _ in ta:
        if cat == "EDIT":
            return n
        n += 1
    return n


# ---- load trajectories + labels ----------------------------------------------
traj = defaultdict(dict)
patch = defaultdict(dict)
for l in open(f"{RES}/arms_traj.jsonl", encoding="utf-8"):
    r = json.loads(l)
    key = (r["iid"], r["arm"], r["seed"])
    traj[key] = commands(r.get("trajectory"))
    patch[key] = (r.get("patch") or "").strip()

labels = defaultdict(lambda: defaultdict(dict))
for l in open(f"{RES}/arms_traj_eval.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r.get("note") == "non_pytest_format_skipped":
        continue
    labels[r["iid"]][r["arm"]][r["seed"]] = r["passed"]


def passes(arm, seeds):
    return sum(1 for s in seeds if arm.get(s))


# ---- per-memory features ------------------------------------------------------
rows = []
for iid in labels:
    B = labels[iid].get("B_full_mem", {})
    for j in (0, 1):
        Cloo = labels[iid].get(f"C_loo_{j}", {})
        eff = passes(B, EFF_SEEDS) - passes(Cloo, EFF_SEEDS)
        for seeds, tag in [(EFF_SEEDS, "eff"), (ALL_SEEDS, "all")]:
            fd, nd, erd, fed, sgd = [], [], [], [], []
            for s in seeds:
                tb = tuples(traj.get((iid, "B_full_mem", s), []))
                tc = tuples(traj.get((iid, f"C_loo_{j}", s), []))
                if not tb and not tc:
                    continue
                fd.append(first_divergence(tb, tc))
                nd.append(n_divergence(tb, tc))
                erd.append(edit_ratio(tb) - edit_ratio(tc))
                fed.append(first_edit_step(tb) - first_edit_step(tc))
                sgd.append(survey_gap(tb) - survey_gap(tc))
            if not fd:
                continue
            rows.append({
                "iid": iid, "mem_idx": j, "eff": eff, "tag": tag,
                "first_divergence": sum(fd) / len(fd),
                "n_divergence": sum(nd) / len(nd),
                "edit_ratio_diff": sum(erd) / len(erd),
                "first_edit_diff": sum(fed) / len(fed),
                "survey_gap_diff": sum(sgd) / len(sgd),
            })


def cls(e):
    return "toxic" if e < 0 else ("positive" if e > 0 else "inert")


eff_rows = [r for r in rows if r["tag"] == "eff"]
print(f"per-memory rows (eff seeds): {len(eff_rows)}")

FEATS = ["first_divergence", "n_divergence", "edit_ratio_diff", "first_edit_diff", "survey_gap_diff"]
for cname in ["toxic", "inert", "positive"]:
    sub = [r for r in eff_rows if cls(r["eff"]) == cname]
    if not sub:
        continue
    n = len(sub)
    parts = "  ".join(f"{f}={sum(r[f] for r in sub)/n:+.3f}" for f in FEATS)
    print(f"  {cname:9s} n={n:2d}  {parts}")


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    return cov / ((vx * vy) ** 0.5) if vx and vy else 0.0


def spearman(xs, ys):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0] * len(v)
        for i, idx in enumerate(o):
            r[idx] = i
        return r
    return pearson(rank(xs), rank(ys))


print("\n=== correlation with eff (fresh labels) ===")
for f in FEATS:
    xs = [r[f] for r in eff_rows]
    ys = [r["eff"] for r in eff_rows]
    print(f"  Pearson({f}, eff) = {pearson(xs, ys):+.3f}   Spearman = {spearman(xs, ys):+.3f}")

# full-block (B vs A)
print("\n=== full-block (B vs A) ===")
agg = defaultdict(float)
n_b = 0
for iid in labels:
    for s in ALL_SEEDS:
        tb = tuples(traj.get((iid, "B_full_mem", s), []))
        ta = tuples(traj.get((iid, "A_no_mem", s), []))
        if not tb and not ta:
            continue
        n_b += 1
        agg["first_divergence"] += first_divergence(tb, ta)
        agg["n_divergence"] += n_divergence(tb, ta)
        agg["edit_ratio_diff"] += edit_ratio(tb) - edit_ratio(ta)
        agg["first_edit_diff"] += first_edit_step(tb) - first_edit_step(ta)
        agg["survey_gap_diff"] += survey_gap(tb) - survey_gap(ta)
if n_b:
    print("  " + "  ".join(f"{f}={agg[f]/n_b:+.3f}" for f in FEATS) + f"  (n={n_b})")

json.dump({"rows": eff_rows, "full_block": {f: agg[f] / n_b for f in FEATS}},
          open(f"{OUT}/stage2b_traj_features.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\ntraj features -> stage2b_traj_features.json")
