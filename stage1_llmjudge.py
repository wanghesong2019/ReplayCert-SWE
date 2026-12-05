#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1 (cont.): LLM-as-a-Judge surrogate vs true LOO causal effect.

For each (task, memory) pair, ask the 14B model itself to judge whether the past
fix would HELP/HURT solving the task, then correlate that judgment with the true
executed LOO effect. If even a strong in-context judge can't predict toxicity,
the "surrogate attribution fails" claim is non-strawman.
"""
import json
import os
from collections import defaultdict

os.environ.setdefault("MSWEA_COST_TRACKING", "ignore_errors")
import litellm

OUT = "/root/failure-replay"
VLLM_BASE = "http://localhost:8030/v1"
MODEL = "openai/Qwen/Qwen2.5-Coder-14B-Instruct"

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

eval_rows = [json.loads(l) for l in open(f"{OUT}/killtest_v2/arms_eval.jsonl", encoding="utf-8")]
by = defaultdict(lambda: defaultdict(dict))
for r in eval_rows:
    if r.get("note") == "non_pytest_format_skipped":
        continue
    by[r["iid"]][r["arm"]][r["seed"]] = r["passed"]

EFF_SEEDS = [2, 3, 4]


def passes(arm, seeds):
    return sum(1 for s in seeds if arm.get(s))


def judge(problem, patch):
    prompt = (
        "You are evaluating whether a historical code fix is useful for solving a new issue.\n\n"
        f"## New issue to solve:\n{problem[:1500]}\n\n"
        f"## Historical fix patch (from a different, similar issue):\n{patch[:1500]}\n\n"
        "If the agent injects this historical patch into its context, will it HELP or HURT "
        "solving the new issue?\n"
        "Answer with exactly one token: HELP, HURT, or NEUTRAL."
    )
    try:
        r = litellm.completion(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            api_base=VLLM_BASE, api_key="EMPTY",
            drop_params=True, max_tokens=8, temperature=0.0,
        )
        ans = (r.choices[0].message.content or "").strip().upper()
        if "HELP" in ans:
            return 1
        if "HURT" in ans:
            return -1
        return 0
    except Exception as e:  # noqa: BLE001
        return None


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
        mem_problem = meta[mem_iid]["problem_statement"]
        mem_patch = meta[mem_iid]["patch"]
        pairs.append((iid, mem_iid, sim, eff, mem_problem, mem_patch))

# judge each pair
judgments = []
for iid, mem_iid, sim, eff, mp, mpatch in pairs:
    j = judge(meta[iid]["problem_statement"], mpatch)
    judgments.append((iid, mem_iid, sim, eff, j))
    print(f"{iid.split('__')[-1]:24s} -> {mem_iid.split('__')[-1]:24s} sim={sim:.3f} eff={eff:+d} judge={j}", flush=True)

valid = [(e, j) for _, _, _, e, j in judgments if j is not None]
effs = [e for e, _ in valid]
js = [j for _, j in valid]


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    return cov / ((vx * vy) ** 0.5) if vx and vy else 0.0


def spearman(xs, ys):
    def rk(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0] * len(v)
        for i, idx in enumerate(o):
            r[idx] = i
        return r
    return pearson(rk(xs), rk(ys))


print(f"\n=== LLM-judge vs true LOO effect (n={len(valid)}) ===")
print(f"Pearson(judge, effect) = {pearson(js, effs):+.3f}")
print(f"Spearman(judge, effect) = {spearman(js, effs):+.3f}")

# confusion: judge says HELP (1) but true effect is toxic (<0), etc.
tp = sum(1 for e, j in valid if j > 0 and e > 0)
fp = sum(1 for e, j in valid if j > 0 and e <= 0)
fn = sum(1 for e, j in valid if j <= 0 and e > 0)
tn = sum(1 for e, j in valid if j <= 0 and e <= 0)
print(f"judge-HELP: true-positive={tp} false-positive(judge says help but actually toxic/inert)={fp}")
print(f"judge-nonHELP: false-negative={fn} true-negative={tn}")
if tp + fp:
    print(f"precision(HELP->actually helpful) = {tp/(tp+fp):.2f}")
