#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2c analysis: does memory hijack the agent's Step-1 action, and does
that hijack correlate with the per-memory LOO causal label (eff = B - C_loo_j)?

Hijack levels (paired at the SAME seed, so only the memory block differs):
  exact      — the raw bash command string differs
  file       — the set of .py file paths referenced differs
Per-memory M_j hijack = B_full_mem vs C_loo_j (drop memory j), matching eff_j.
"""
import json
import re
from collections import defaultdict

OUT = "/root/failure-replay"
RES = f"{OUT}/killtest_v2"

FILE_RE = re.compile(r"[\w./-]+\.py")
EFF_SEEDS = [2, 3, 4]
ALL_SEEDS = [0, 1, 2, 3, 4]


def targets(action):
    files = set(FILE_RE.findall(action or ""))
    verbs = {w for w in ["ls", "cat", "grep", "find", "sed", "python", "echo",
                         "head", "tail", "cd", "git", "pytest"] if w in (action or "")}
    return files, verbs


# ---- load probes + labels ----------------------------------------------------
probes = [json.loads(l) for l in open(f"{RES}/step1_probes.jsonl", encoding="utf-8")]
act = defaultdict(dict)  # (iid, arm, seed) -> action
raw = defaultdict(dict)
for p in probes:
    key = (p["iid"], p["arm"], p["seed"])
    act[key] = p["action"]
    raw[key] = p["raw"]

eval_rows = [json.loads(l) for l in open(f"{RES}/arms_eval.jsonl", encoding="utf-8")]
by = defaultdict(lambda: defaultdict(dict))
for r in eval_rows:
    if r.get("note") == "non_pytest_format_skipped":
        continue
    by[r["iid"]][r["arm"]][r["seed"]] = r["passed"]


def passes(arm, seeds):
    return sum(1 for s in seeds if arm.get(s))


# ---- per-memory hijack + label ----------------------------------------------
rows = []  # per memory: {iid, mem_idx, eff, hijack_exact, hijack_file} on EFF_SEEDS
for iid, arms in by.items():
    B = arms.get("B_full_mem", {})
    for j in (0, 1):
        Cloo = arms.get(f"C_loo_{j}", {})
        eff = passes(B, EFF_SEEDS) - passes(Cloo, EFF_SEEDS)
        for seeds, tag in [(EFF_SEEDS, "eff"), (ALL_SEEDS, "all")]:
            h_exact = h_file = 0
            n_seen = 0
            for s in seeds:
                b = act.get((iid, "B_full_mem", s))
                c = act.get((iid, f"C_loo_{j}", s))
                if b is None or c is None:
                    continue
                n_seen += 1
                if b != c:
                    h_exact += 1
                bf, _ = targets(b)
                cf, _ = targets(c)
                if bf != cf:
                    h_file += 1
            rate = (h_exact / n_seen, h_file / n_seen) if n_seen else (None, None)
            if tag == "eff":
                rows.append({"iid": iid, "mem_idx": j, "eff": eff,
                             "hijack_exact": rate[0], "hijack_file": rate[1]})

# ---- aggregate by label class ------------------------------------------------
def cls(eff):
    return "toxic" if eff < 0 else ("positive" if eff > 0 else "inert")


print(f"per-memory rows: {len(rows)}")
for cname in ["toxic", "inert", "positive"]:
    sub = [r for r in rows if cls(r["eff"]) == cname]
    if not sub:
        continue
    he = [r["hijack_exact"] for r in sub if r["hijack_exact"] is not None]
    hf = [r["hijack_file"] for r in sub if r["hijack_file"] is not None]
    print(f"  {cname:9s} n={len(sub):2d}  hijack_exact={sum(he)/len(he):.2f} "
          f"hijack_file={sum(hf)/len(hf):.2f}")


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


for feat in ["hijack_exact", "hijack_file"]:
    valid = [(r[feat], r["eff"]) for r in rows if r[feat] is not None]
    xs = [v[0] for v in valid]
    ys = [v[1] for v in valid]
    print(f"\nPearson({feat}, eff) = {pearson(xs, ys):+.3f}   "
          f"Spearman = {spearman(xs, ys):+.3f}   (n={len(valid)})")

# ---- full-block hijack (B vs A) for reference ---------------------------------
full_exact = full_file = n_full = 0
for iid in by:
    for s in ALL_SEEDS:
        a = act.get((iid, "A_no_mem", s))
        b = act.get((iid, "B_full_mem", s))
        if a is None or b is None:
            continue
        n_full += 1
        if a != b:
            full_exact += 1
        if targets(a)[0] != targets(b)[0]:
            full_file += 1
print(f"\nfull-block hijack (B vs A): exact={full_exact}/{n_full}={full_exact/n_full:.2f}  "
      f"file={full_file}/{n_full}={full_file/n_full:.2f}")

# save per-memory hijack features for later merge with static feature matrix
json.dump({"rows": rows}, open(f"{OUT}/stage2c_hijack.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\nper-memory hijack -> stage2c_hijack.json")
