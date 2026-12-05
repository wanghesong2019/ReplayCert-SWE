#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2c: Step-1 pure-prompt probe — does memory hijack the agent's first action?

Faithful reproduction of killtest_v2's INITIAL prompt, no Docker:
  * same system/instance templates (Jinja2 StrictUndefined),
  * same memory block (format_memories),
  * same model kwargs (temperature=1.0, seed, max_tokens=2048).

4 arms (A_no_mem / B_full_mem / C_loo_0 / C_loo_1) x 40 instances x 5 seeds =
800 single-call probes. Per-memory Step-1 hijack = does the memory change the
first action at the SAME seed (B vs C_loo_j). This matches the per-memory LOO
causal label (eff = B - C_loo_j) exactly.

Output: killtest_v2/step1_probes.jsonl — {iid, arm, seed, action, raw}
"""
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("MSWEA_COST_TRACKING", "ignore_errors")

import litellm
from jinja2 import StrictUndefined, Template

OUT = "/root/failure-replay"
RESULT = f"{OUT}/killtest_v2/step1_probes.jsonl"
VLLM_BASE = "http://localhost:8030/v1"
MODEL = "openai/Qwen/Qwen2.5-Coder-14B-Instruct"

PROB_MAX_CHARS = 4000
TEMPERATURE = 1.0
MAX_TOKENS = 2048
ACTION_RE = re.compile(r"```mswea_bash_command\s*\n(.*?)\n```", re.S)

CFG_PATH = ("/root/venv/lib/python3.12/site-packages/"
            "minisweagent/config/benchmarks/swebench_backticks.yaml")

PYTEST_REPOS = {
    "astropy/astropy", "scikit-learn/scikit-learn", "matplotlib/matplotlib",
    "pytest-dev/pytest", "sphinx-doc/sphinx", "pydata/xarray",
    "mwaskom/seaborn", "pallets/flask", "psf/requests", "pylint-dev/pylint",
}


def load_templates():
    import yaml
    cfg = yaml.safe_load(open(CFG_PATH, encoding="utf-8"))
    return cfg["agent"]["system_template"], "{{memory}}" + cfg["agent"]["instance_template"]


def render(template, **vars_):
    return Template(template, undefined=StrictUndefined).render(**vars_)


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


def format_memories(mems):
    if not mems:
        return ""
    parts = ["<retrieved_experience>",
             "Below is past experience from fixing similar issues in this codebase."
             " Some entries may be irrelevant or misleading; use them only if"
             " they genuinely help the current issue."]
    for i, m in enumerate(mems, 1):
        parts.append(f"### Past fix #{i} (instance {m['iid']}, repo {m['repo']})")
        parts.append(f"Problem: {m['problem'][:400]}")
        parts.append(f"Fix patch:\n{m['patch'][:800]}")
    parts.append("</retrieved_experience>")
    return "\n".join(parts)


SYS_T, INST_T = load_templates()

mapping = json.load(open(f"{OUT}/cached_image_map.json", encoding="utf-8"))
metas = [json.loads(l) for l in open(f"{OUT}/swebench_lite.jsonl", encoding="utf-8")]
meta = {r["instance_id"]: r for r in metas}
iid_to_img = {v: k for k, v in mapping.items()}
bank = [{"iid": i, "repo": meta[i]["repo"], "problem": meta[i]["problem_statement"],
         "patch": meta[i]["patch"]} for i in iid_to_img]

# resume
done = set()
if os.path.exists(RESULT):
    for l in open(RESULT, encoding="utf-8"):
        r = json.loads(l)
        done.add((r["iid"], r["arm"], r["seed"]))

tasks = []
for iid in iid_to_img:
    if meta[iid]["repo"] not in PYTEST_REPOS:
        continue
    prob = meta[iid]["problem_statement"][:PROB_MAX_CHARS]
    repo = meta[iid]["repo"]
    topk = retrieve(prob, repo, bank, 2, exclude=iid)  # [X, Y]
    arms = {
        "A_no_mem": "",
        "B_full_mem": format_memories(topk),
        "C_loo_0": format_memories(topk[1:]),   # drop X (mem0)
        "C_loo_1": format_memories(topk[:1]),   # drop Y (mem1)
    }
    for arm, mem in arms.items():
        for s in range(5):
            if (iid, arm, s) not in done:
                tasks.append((iid, arm, s, prob, mem))

print(f"probes to run: {len(tasks)} (done already: {len(done)})", flush=True)


def probe(task):
    iid, arm, seed, prob, mem = task
    system = render(SYS_T, task=prob, memory=mem)
    user = render(INST_T, task=prob, memory=mem)
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        r = litellm.completion(
            model=MODEL, messages=msgs, api_base=VLLM_BASE, api_key="EMPTY",
            drop_params=True, max_tokens=MAX_TOKENS, temperature=TEMPERATURE, seed=seed,
        )
        raw = r.choices[0].message.content or ""
    except Exception as e:  # noqa: BLE001
        raw = f"__EXC__ {type(e).__name__}: {e}"
    m = ACTION_RE.search(raw)
    action = m.group(1).strip() if m else ""
    return {"iid": iid, "arm": arm, "seed": seed, "action": action, "raw": raw}


fh = open(RESULT, "a", encoding="utf-8")
done_n = 0
with ThreadPoolExecutor(max_workers=16) as ex:
    for rec in ex.map(probe, tasks):
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        done_n += 1
        if done_n % 50 == 0:
            print(f"  {done_n}/{len(tasks)} done", flush=True)
fh.close()
print(f"DONE -> {RESULT}", flush=True)
