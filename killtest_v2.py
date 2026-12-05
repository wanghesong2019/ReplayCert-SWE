#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Clean kill-test v2: seed-repeated counterfactual memory experiment.

Fixes over v1:
  * seed repetition (S seeds per arm) to separate memory's causal effect from
    sampling noise — hardfault #2 of the v1 finding.
  * difficulty-scan mode (A_no_mem only) so "frontier" is measured, not post-hoc.

Modes:
  scan   python3 killtest_v2.py scan <N> <S>        # A_no_mem on N diverse pytest-repo
                                                    #   instances, S seeds each -> difficulty map
  arms   python3 killtest_v2.py arms <iids> <S>     # full A/B/C arms on the given comma-sep
                                                    #   instance list, S seeds each -> causal effect
  arms   python3 killtest_v2.py arms N <S>          # full arms on the first N diverse instances

Output: killtest_v2/{scan,arms}.jsonl  — one line per run:
  {iid, arm, seed, exit_status, patch}
Pass/fail comes later from phase2_eval_v2.py (FAIL_TO_PASS).
"""
import json
import os
import subprocess
import sys
import time

os.environ.setdefault("MSWEA_COST_TRACKING", "ignore_errors")

import yaml
from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.docker import DockerEnvironment
from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel


def truncate_observations(messages, max_chars=3000):
    """Cap EVERY user-observation (tool output) to max_chars via head+tail, so a
    single huge `cat`/`pytest` output can't blow the 32K context."""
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
    """LitellmTextbasedModel with observation-output truncation to bound context."""
    def _prepare_messages_for_api(self, messages):
        return super()._prepare_messages_for_api(truncate_observations(messages))

VLLM_BASE = "http://localhost:8030/v1"
MODEL = "openai/Qwen/Qwen2.5-Coder-14B-Instruct"
OUT_DIR = "/root/failure-replay"
RESULT_DIR = "/root/failure-replay/killtest_v2"
STEP_LIMIT = 15
PROB_MAX_CHARS = 4000
TEMPERATURE = 1.0  # match v1 default; higher temp -> seeds differ more
CFG_PATH = ("/root/venv/lib/python3.12/site-packages/"
            "minisweagent/config/benchmarks/swebench_backticks.yaml")

# repos whose FAIL_TO_PASS ids are pytest-node-format (evaluatable by phase2_eval_v2).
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
        if exclude is not None and m["iid"] == exclude:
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
    """One attempt; returns (status, diff)."""
    env = DockerEnvironment(image=image, cwd="/testbed", run_args=[])
    agent = DefaultAgent(model, env,
                         system_template=sys_t,
                         instance_template=inst_t,
                         step_limit=STEP_LIMIT, cost_limit=30.0)
    status = "UNKNOWN"
    try:
        r = agent.run(prob, memory=mem_block)
        status = str(r.get("exit_status"))
    except Exception as e:  # noqa: BLE001
        status = f"EXC {type(e).__name__}: {e}"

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
    return status, diff


def run_arm(model, image, iid, arm, seed, prob, mem_block, sys_t, inst_t, out_fh, retries=2):
    for attempt in range(retries + 1):
        try:
            status, diff = _run_once(model, image, iid, arm, seed, prob, mem_block, sys_t, inst_t)
        except Exception as e:  # noqa: BLE001
            status, diff = f"EXC {type(e).__name__}: {e}", ""
        # retry on transient docker-run timeouts (shared-server contention)
        if attempt < retries and "TimeoutExpired" in status:
            print(f"[{iid}] {arm} seed={seed} docker timeout, retry {attempt+1}/{retries}",
                  flush=True)
            time.sleep(10)
            continue
        break

    rec = {"iid": iid, "arm": arm, "seed": seed, "exit_status": status, "patch": diff}
    out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    out_fh.flush()
    print(f"[{iid}] {arm} seed={seed} -> {status} (patch {len(diff)} chars)", flush=True)


def load_meta():
    mapping = json.load(open(f"{OUT_DIR}/cached_image_map.json", encoding="utf-8"))
    metas = [json.loads(l) for l in open(f"{OUT_DIR}/swebench_lite.jsonl", encoding="utf-8")]
    meta = {r["instance_id"]: r for r in metas}
    iid_to_img = {v: k for k, v in mapping.items()}
    return meta, iid_to_img


def diverse_pytest_iids(meta, iid_to_img):
    """Cached pytest-repo iids, round-robin across repos for difficulty spread."""
    by_repo = {}
    for iid in iid_to_img:
        repo = meta[iid]["repo"]
        if repo in PYTEST_REPOS:
            by_repo.setdefault(repo, []).append(iid)
    ordered = []
    repos = sorted(by_repo)
    maxlen = max(len(v) for v in by_repo.values())
    for k in range(maxlen):
        for repo in repos:
            if k < len(by_repo[repo]):
                ordered.append(by_repo[repo][k])
    return ordered


def main():
    mode = sys.argv[1]
    S = int(sys.argv[-1])
    os.makedirs(RESULT_DIR, exist_ok=True)
    sys_t, inst_t = load_templates()
    meta, iid_to_img = load_meta()
    pytest_iids = diverse_pytest_iids(meta, iid_to_img)

    bank = [{"iid": i, "repo": meta[i]["repo"],
             "problem": meta[i]["problem_statement"],
             "patch": meta[i]["patch"]} for i in iid_to_img]

    models = {s: make_model(s) for s in range(S)}
    out_path = f"{RESULT_DIR}/{mode}.jsonl"

    # resume: skip (iid, arm, seed) already present in the output file
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path, encoding="utf-8"):
            l = l.strip()
            if l:
                r = json.loads(l)
                done.add((r["iid"], r["arm"], r["seed"]))
        if done:
            print(f"RESUME: skipping {len(done)} already-completed runs", flush=True)

    if mode == "scan":
        N = int(sys.argv[2])
        test_iids = pytest_iids[:N]
        print(f"SCAN: {len(test_iids)} instances x {S} seeds (A_no_mem only)", flush=True)
        with open(out_path, "a", encoding="utf-8") as fh:
            for iid in test_iids:
                if subprocess.run(["docker", "image", "inspect", iid_to_img[iid]],
                                  capture_output=True).returncode != 0:
                    continue
                prob = meta[iid]["problem_statement"][:PROB_MAX_CHARS]
                for s in range(S):
                    if (iid, "A_no_mem", s) in done:
                        continue
                    run_arm(models[s], iid_to_img[iid], iid, "A_no_mem", s,
                            prob, "", sys_t, inst_t, fh)

    elif mode == "arms":
        arg = sys.argv[2]
        if "," in arg:
            test_iids = arg.split(",")
        else:
            test_iids = pytest_iids[:int(arg)]
        K = 2
        print(f"ARMS: {len(test_iids)} instances x {S} seeds x 4 arms", flush=True)
        with open(out_path, "a", encoding="utf-8") as fh:
            for iid in test_iids:
                if subprocess.run(["docker", "image", "inspect", iid_to_img[iid]],
                                  capture_output=True).returncode != 0:
                    continue
                prob = meta[iid]["problem_statement"][:PROB_MAX_CHARS]
                repo = meta[iid]["repo"]
                topk = retrieve(prob, repo, bank, K, exclude=iid)
                arms = [("A_no_mem", ""), ("B_full_mem", format_memories(topk))]
                for j in range(len(topk)):
                    reduced = topk[:j] + topk[j + 1:]
                    arms.append((f"C_loo_{j}", format_memories(reduced)))
                for arm, mem in arms:
                    for s in range(S):
                        if (iid, arm, s) in done:
                            continue
                        run_arm(models[s], iid_to_img[iid], iid, arm, s,
                                prob, mem, sys_t, inst_t, fh)
    else:
        print("usage: killtest_v2.py scan <N> <S> | arms <iids|N> <S>", file=sys.stderr)
        sys.exit(1)

    print(f"\nDONE. results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
