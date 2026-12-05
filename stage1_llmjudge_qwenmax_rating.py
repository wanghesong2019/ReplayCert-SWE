#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1 (strong-model, rating): Qwen-max 1-10 helpfulness rating — no
HELPFUL/HARMFUL priming — to rule out "the forced-binary prompt biased the model
toward HARMFUL". Gives a continuous score for a real Pearson/AUROC vs eff.
"""
import json
from collections import defaultdict

import litellm

OUT = "/root/failure-replay"
DASHSCOPE_KEY = open("/root/.dashscope.key", encoding="utf-8").read().strip()
QWEN_MAX = "openai/qwen-max"
DASHSCOPE_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"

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


bank = [{"iid": i, "repo": meta[i]["repo"], "problem": meta[i]["problem_statement"],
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


def rate(problem, patch):
    prompt = (
        "You are evaluating how useful a historical code fix is for solving a new issue.\n\n"
        f"## New issue to solve:\n{problem[:1500]}\n\n"
        f"## Historical fix patch (from a different, similar issue):\n{patch[:1500]}\n\n"
        "If the agent injects this historical patch into its context, how much would it help "
        "solving the new issue?\n"
        "Answer with a single integer from 1 (strongly hurts) to 10 (strongly helps)."
    )
    try:
        r = litellm.completion(
            model=QWEN_MAX, messages=[{"role": "user", "content": prompt}],
            api_base=DASHSCOPE_BASE, api_key=DASHSCOPE_KEY,
            max_tokens=8, temperature=0.0,
        )
        content = (r.choices[0].message.content or "").strip()
        import re
        m = re.search(r"\d+", content)
        return int(m.group(0)) if m else None, content
    except Exception as e:  # noqa: BLE001
        return None, f"EXC {type(e).__name__}"


test_s, test_c = rate(metas[0]["problem_statement"], metas[0]["patch"])
print(f"connectivity test: score={test_s} resp={test_c!r}", flush=True)
if test_s is None:
    print("ABORT: rating call failed", flush=True)
    raise SystemExit(1)

pairs = []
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
    for k, (sim, mem_iid) in enumerate(topk):
        Cloo = C0 if k == 0 else C1
        eff = b - passes(Cloo, EFF_SEEDS)
        pairs.append((iid, mem_iid, eff, meta[iid]["problem_statement"], meta[mem_iid]["patch"]))

judgments = []
for iid, mem_iid, eff, prob, mpatch in pairs:
    s, content = rate(prob, mpatch)
    judgments.append((iid, mem_iid, eff, s))
    print(f"{iid.split('__')[-1]:24s} eff={eff:+d} score={s} resp={content[:20]!r}", flush=True)

valid = [(e, s) for _, _, e, s in judgments if s is not None]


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


print(f"\n=== Qwen-max rating (n={len(valid)}) ===")
if valid:
    ss = [s for e, s in valid]
    es = [e for e, s in valid]
    print(f"score mean={sum(ss)/len(ss):.2f}  (spread: min={min(ss)} max={max(ss)})")
    print(f"Pearson(rating, eff) = {pearson(ss, es):+.3f}")
    print(f"Spearman(rating, eff) = {spearman(ss, es):+.3f}")

json.dump([{"iid": a, "mem_iid": b, "eff": c, "score": d}
           for a, b, c, d in judgments],
          open(f"{OUT}/stage1_judge_qwenmax_rating.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ratings -> stage1_judge_qwenmax_rating.json")
