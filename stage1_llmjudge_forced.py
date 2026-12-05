#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1 (fix): forced-binary LLM-as-a-Judge — closes the 96%-NEUTRAL strawman.

Same 80 (task, memory) pairs as stage1_llmjudge.py, but the prompt REMOVES the
NEUTRAL escape hatch and forces HELPFUL vs HARMFUL. Also pulls first-token
logprobs to build a continuous score (softmax over HELP/HARM tokens). If even a
forced-choice judge can't predict execution toxicity, the "surrogate fails"
claim is airtight against the "NEUTRAL was a prompt artifact" attack.
"""
import json
import math
from collections import defaultdict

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


def judge_forced(problem, patch):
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
            model=MODEL, messages=[{"role": "user", "content": prompt}],
            api_base=VLLM_BASE, api_key="EMPTY", drop_params=True,
            max_tokens=4, temperature=0.0, logprobs=True, top_logprobs=10,
        )
        content = (r.choices[0].message.content or "").strip().upper()
        if "HELP" in content:
            binary = 1
        elif "HURT" in content or "HARM" in content:
            binary = -1
        else:
            binary = 0
        # continuous score from first-token logprobs (best-effort)
        score = None
        try:
            top = r.choices[0].logprobs.content[0].top_logprobs
            lp_help = lp_harm = -1e9
            for t in top:
                tok = (t.token or "").upper()
                lp = t.logprob
                if "HELP" in tok:
                    lp_help = max(lp_help, lp)
                if "HARM" in tok or "HURT" in tok:
                    lp_harm = max(lp_harm, lp)
            if lp_help > -1e8 and lp_harm > -1e8:
                e1, e2 = math.exp(lp_help), math.exp(lp_harm)
                score = (e1 - e2) / (e1 + e2)
        except Exception:  # noqa: BLE001
            score = None
        return binary, score, content
    except Exception as e:  # noqa: BLE001
        return None, None, f"EXC {type(e).__name__}"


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
        pairs.append((iid, mem_iid, sim, eff, meta[iid]["problem_statement"], meta[mem_iid]["patch"]))

judgments = []
for iid, mem_iid, sim, eff, prob, mpatch in pairs:
    binary, score, content = judge_forced(prob, mpatch)
    judgments.append((iid, mem_iid, eff, binary, score))
    print(f"{iid.split('__')[-1]:24s} eff={eff:+d} binary={binary} score={score} "
          f"resp={content[:20]!r}", flush=True)

valid_b = [(e, b) for _, _, e, b, _ in judgments if b is not None and b != 0]
valid_s = [(e, s) for _, _, e, _, s in judgments if s is not None]


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    return cov / ((vx * vy) ** 0.5) if vx and vy else 0.0


print(f"\n=== forced-binary judge (n_binary={len(valid_b)}, n_score={len(valid_s)}) ===")
if valid_b:
    bs = [b for e, b in valid_b]
    es = [e for e, b in valid_b]
    print(f"HELP rate = {sum(1 for b in bs if b > 0)/len(bs):.2f}  (was 96% NEUTRAL before)")
    print(f"Pearson(binary, eff) = {pearson(bs, es):+.3f}")
    tp = sum(1 for e, b in valid_b if b > 0 and e > 0)
    fp = sum(1 for e, b in valid_b if b > 0 and e <= 0)
    print(f"precision(HELP -> actually positive) = {tp/(tp+fp):.2f}" if tp + fp else "no HELP")
if valid_s:
    ss = [s for _, s in valid_s]
    es = [e for _, e in valid_s]
    print(f"Pearson(logprob_score, eff) = {pearson(ss, es):+.3f}")

json.dump([{"iid": a, "mem_iid": b, "eff": c, "binary": d, "score": e}
           for a, b, c, d, e in judgments],
          open(f"{OUT}/stage1_judge_forced.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("judgments -> stage1_judge_forced.json")
