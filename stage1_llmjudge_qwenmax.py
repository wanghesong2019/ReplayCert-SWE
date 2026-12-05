#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1 (strong-model): Qwen-max forced-binary judge, same 80 pairs + same
prompt as the 14B version, to test whether a STRONGER model's judgment predicts
execution toxicity where the 14B failed.

API key is read at runtime from the server keyfile (never hardcoded / printed).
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


def judge_qwenmax(problem, patch):
    prompt = (
        "You are evaluating whether a historical code fix is useful for solving a new issue.\n\n"
        f"## New issue to solve:\n{problem[:1500]}\n\n"
        f"## Historical fix patch (from a different, similar issue):\n{patch[:1500]}\n\n"
        "If the agent injects this historical patch into its context, will it HELP or HURT "
        "solving the new issue?\n"
        "You MUST answer with exactly one word: HELPFUL or HARMFUL. No other words."
    )
    try:
        r = litellm.completion(
            model=QWEN_MAX, messages=[{"role": "user", "content": prompt}],
            api_base=DASHSCOPE_BASE, api_key=DASHSCOPE_KEY,
            max_tokens=4, temperature=0.0,
        )
        content = (r.choices[0].message.content or "").strip().upper()
        if "HELP" in content:
            return 1, content
        if "HURT" in content or "HARM" in content:
            return -1, content
        return 0, content
    except Exception as e:  # noqa: BLE001
        return None, f"EXC {type(e).__name__}: {e}"


# quick connectivity test
test_b, test_c = judge_qwenmax(metas[0]["problem_statement"], metas[0]["patch"])
print(f"connectivity test: binary={test_b} resp={test_c!r}", flush=True)
if test_b is None:
    print("ABORT: Qwen-max call failed. Check key / model name / network.", flush=True)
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
    binary, content = judge_qwenmax(prob, mpatch)
    judgments.append((iid, mem_iid, eff, binary))
    print(f"{iid.split('__')[-1]:24s} eff={eff:+d} binary={binary} resp={content[:20]!r}", flush=True)

valid = [(e, b) for _, _, e, b in judgments if b is not None and b != 0]


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    return cov / ((vx * vy) ** 0.5) if vx and vy else 0.0


print(f"\n=== Qwen-max forced-binary (n={len(valid)}) ===")
if valid:
    bs = [b for e, b in valid]
    es = [e for e, b in valid]
    print(f"HELP rate = {sum(1 for b in bs if b > 0)/len(bs):.2f}")
    print(f"Pearson(binary, eff) = {pearson(bs, es):+.3f}")
    tp = sum(1 for e, b in valid if b > 0 and e > 0)
    fp = sum(1 for e, b in valid if b > 0 and e <= 0)
    print(f"precision(HELP -> positive) = {tp/(tp+fp):.2f}" if tp + fp else "no HELP")

json.dump([{"iid": a, "mem_iid": b, "eff": c, "binary": d}
           for a, b, c, d in judgments],
          open(f"{OUT}/stage1_judge_qwenmax.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("judgments -> stage1_judge_qwenmax.json")
