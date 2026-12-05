#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kill-test v3: 4-arm counterfactual re-run WITH full step-by-step trajectory dump.

Identical agent/prompt/model to killtest_v2 (14B, STEP_LIMIT=15, truncation,
self-leak-fixed retrieve), but (1) persists the full agent.messages trajectory,
(2) parallelizes with a thread pool. 4 arms (A_no_mem / B_full_mem / C_loo_0 /
C_loo_1) so per-memory behavioral-shift features (B vs C_loo_j) match the
per-memory LOO labels.

Output: killtest_v2/arms_traj.jsonl — one line per run:
  {iid, arm, seed, exit_status, patch, trajectory:[messages]}
"""
import json
import os
import subprocess
import sys
import threading
import time

os.environ.setdefault("MSWEA_COST_TRACKING", "ignore_errors")

import yaml
from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.docker import DockerEnvironment
from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel


def truncate_observations(messages, max_chars=3000):
    seen_first_user = False
    out = []
    for m in messages:
        if m.get("role") == "user":
            if seen_first_user:
                content = m.get("content", "")
                if isinstance(content, str) and len(content) > max_chars:
                    m2 = dict(m)
                    half = max_chars // 2
                    m2["content"] = (content[:half] +
                                     f"\n...[truncated {len(content) - max_chars} chars]...\n" +
                                     content[-half:])
                    out.append(m2)
                    continue
            else:
                seen_first_user = True
        out.append(m)
    return out


class TruncatingModel(LitellmTextbasedModel):
    def _prepare_messages_for_api(self, messages):
        return super()._prepare_messages_for_api(truncate_observations(messages))


VLLM_BASE = "http://localhost:8030/v1"
MODEL = "openai/Qwen/Qwen2.5-Coder-14B-Instruct"
OUT_DIR = "/root/failure-replay"
RESULT_DIR = "/root/failure-replay/killtest_v2"
OUT_PATH = f"{RESULT_DIR}/arms_traj.jsonl"
STEP_LIMIT = 15
PROB_MAX_CHARS = 4000
TEMPERATURE = 1.0
CFG_PATH = ("/root/venv/lib/python3.12/site-packages/"
            "minisweagent/config/benchmarks/swebench_backticks.yaml")
WORKERS = int(os.environ.get("TRAJ_WORKERS", "6"))

PYTEST_REPOS = {
    "astropy/astropy", "scikit-learn/scikit-learn", "matplotlib/matplotlib",
    "pytest-dev/pytest", "sphinx-doc/sphinx", "pydata/xarray",
    "mwaskom/seaborn", "pallets/flask", "psf/requests", "pylint-dev/pylint",
}


def load_templates():
    cfg = yaml.safe_load(open(CFG_PATH, encoding="utf-8"))
    return cfg["agent"]["system_template"], "{{memory}}" + cfg["agent"]["instance_template"]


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


def make_model(seed):
    return TruncatingModel(
        model_name=MODEL,
        model_kwargs={"api_base": VLLM_BASE, "api_key": "EMPTY",
                      "drop_params": True, "max_tokens": 2048,
                      "temperature": TEMPERATURE, "seed": seed},
    )


def _run_once(model, image, iid, arm, seed, prob, mem_block, sys_t, inst_t):
    env = DockerEnvironment(image=image, cwd="/testbed", run_args=[])
    agent = DefaultAgent(model, env, system_template=sys_t, instance_template=inst_t,
                         step_limit=STEP_LIMIT, cost_limit=30.0)
    status = "UNKNOWN"
    traj = None
    try:
        r = agent.run(prob, memory=mem_block)
        status = str(r.get("exit_status"))
        traj = agent.messages
    except Exception as e:  # noqa: BLE001
        status = f"EXC {type(e).__name__}: {e}"
        try:
            traj = agent.messages
        except Exception:  # noqa: BLE001
            traj = None

    cid = getattr(env, "container_id", None)
    diff = ""
    if cid:
        try:
            p = subprocess.run(["docker", "exec", cid, "git", "-C", "/testbed", "diff"],
                               capture_output=True, text=True, timeout=120)
            diff = p.stdout
        except Exception as e:  # noqa: BLE001
            diff = f"DIFF_EXC {e}"
        try:
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True, timeout=60)
        except Exception:  # noqa: BLE001
            pass
    return status, diff, traj


def run_one(task, retries=2):
    iid, arm, seed, prob, mem_block, sys_t, inst_t, image = task
    for attempt in range(retries + 1):
        try:
            status, diff, traj = _run_once(make_model(seed), image, iid, arm, seed,
                                           prob, mem_block, sys_t, inst_t)
        except Exception as e:  # noqa: BLE001
            status, diff, traj = f"EXC {type(e).__name__}: {e}", "", None
        if attempt < retries and "TimeoutExpired" in status:
            time.sleep(10)
            continue
        break
    return {"iid": iid, "arm": arm, "seed": seed, "exit_status": status,
            "patch": diff, "trajectory": traj}


def load_meta():
    mapping = json.load(open(f"{OUT_DIR}/cached_image_map.json", encoding="utf-8"))
    metas = [json.loads(l) for l in open(f"{OUT_DIR}/swebench_lite.jsonl", encoding="utf-8")]
    meta = {r["instance_id"]: r for r in metas}
    iid_to_img = {v: k for k, v in mapping.items()}
    return meta, iid_to_img


def main():
    S = 5
    sys_t, inst_t = load_templates()
    meta, iid_to_img = load_meta()
    os.makedirs(RESULT_DIR, exist_ok=True)

    bank = [{"iid": i, "repo": meta[i]["repo"], "problem": meta[i]["problem_statement"],
             "patch": meta[i]["patch"]} for i in iid_to_img]

    # resume
    done = set()
    if os.path.exists(OUT_PATH):
        for l in open(OUT_PATH, encoding="utf-8"):
            l = l.strip()
            if l:
                done.add(tuple(json.loads(l)[k] for k in ("iid", "arm", "seed")))
        if done:
            print(f"RESUME: skipping {len(done)} done", flush=True)

    # build tasks: 4 arms x 5 seeds over all pytest-repo instances
    tasks = []
    for iid in iid_to_img:
        if meta[iid]["repo"] not in PYTEST_REPOS:
            continue
        if subprocess.run(["docker", "image", "inspect", iid_to_img[iid]],
                          capture_output=True).returncode != 0:
            continue
        prob = meta[iid]["problem_statement"][:PROB_MAX_CHARS]
        repo = meta[iid]["repo"]
        topk = retrieve(prob, repo, bank, 2, exclude=iid)
        arms = [("A_no_mem", ""), ("B_full_mem", format_memories(topk))]
        for j in range(len(topk)):
            reduced = topk[:j] + topk[j + 1:]
            arms.append((f"C_loo_{j}", format_memories(reduced)))
        for arm, mem in arms:
            for s in range(S):
                if (iid, arm, s) not in done:
                    tasks.append((iid, arm, s, prob, mem, sys_t, inst_t, iid_to_img[iid]))

    print(f"TRAJ: {len(tasks)} runs x {WORKERS} workers -> {OUT_PATH}", flush=True)
    lock = threading.Lock()
    n_done = [0]

    def worker(task):
        rec = run_one(task)
        with lock:
            with open(OUT_PATH, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_done[0] += 1
            if n_done[0] % 20 == 0:
                print(f"  {n_done[0]}/{len(tasks)} done", flush=True)
        return rec

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        list(ex.map(worker, tasks))

    print(f"\nDONE -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
