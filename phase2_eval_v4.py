#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 2 eval v4: PARALLEL robust re-eval of arms_traj.jsonl.

6-worker thread pool (pytest/Docker are subprocess-bound, GIL released), resume
from existing arms_traj_eval.jsonl, per-run TimeoutExpired -> note (no crash),
container sleep 1800 (>= pytest timeout 900) so the --rm container never dies
before pytest finishes.
"""
import json
import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

OUT = "/root/failure-replay"
RES = "/root/failure-replay/killtest_v2"
WORKERS = int(os.environ.get("EVAL_WORKERS", "6"))


def load_meta():
    metas = [json.loads(l) for l in open(f"{OUT}/swebench_lite.jsonl", encoding="utf-8")]
    meta = {r["instance_id"]: r for r in metas}
    img_map = json.load(open(f"{OUT}/cached_image_map.json", encoding="utf-8"))
    iid_to_img = {v: k for k, v in img_map.items()}
    return meta, iid_to_img


def docker(cmd, input_str=None, timeout=180):
    r = subprocess.run(cmd, input=input_str, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr


def is_pytest_ids(f2p):
    return all("::" in t for t in f2p)


def run_pytest(iid, image, f2p, agent_diff, test_patch):
    agent_diff = (agent_diff or "").rstrip() + "\n"
    test_patch = (test_patch or "").rstrip() + "\n"
    cid = docker(["docker", "run", "-d", "--rm", image, "sleep", "1800"])[1].strip()
    try:
        for patch, label in [(agent_diff, "agent"), (test_patch, "test")]:
            rc, out, err = docker(["docker", "exec", "-i", cid, "git", "-C", "/testbed", "apply",
                                   "--whitespace=nowarn"], input_str=patch)
            if rc != 0:
                rc, out, err = docker(["docker", "exec", "-i", cid, "patch", "-p1", "-f"],
                                      input_str=patch)
                if rc != 0:
                    return False, f"{label} patch apply failed: {err[:200]}"
        test_ids = " ".join(f2p)
        run_cmd = f"cd /testbed && pytest -rA --tb=short {test_ids} 2>&1 | tail -40"
        rc, out, err = docker(["docker", "exec", cid, "bash", "-lc", run_cmd], timeout=900)
        return (rc == 0), out[-600:]
    finally:
        docker(["docker", "rm", "-f", cid], timeout=60)


def process(rec, meta, iid_to_img):
    iid, arm, seed = rec["iid"], rec["arm"], rec["seed"]
    diff = (rec.get("patch") or "").strip()
    if not diff:
        return {"iid": iid, "arm": arm, "seed": seed, "passed": False, "note": "empty_patch"}
    if iid not in meta or iid not in iid_to_img:
        return {"iid": iid, "arm": arm, "seed": seed, "passed": False, "note": "no_meta"}
    inst = meta[iid]
    f2p = inst["FAIL_TO_PASS"]
    if isinstance(f2p, str):
        f2p = json.loads(f2p)
    if not is_pytest_ids(f2p):
        return {"iid": iid, "arm": arm, "seed": seed, "passed": False, "note": "non_pytest_format_skipped"}
    try:
        passed, detail = run_pytest(iid, iid_to_img[iid], f2p, diff, inst["test_patch"])
        return {"iid": iid, "arm": arm, "seed": seed, "passed": passed}
    except subprocess.TimeoutExpired:
        return {"iid": iid, "arm": arm, "seed": seed, "passed": False, "note": "timeout"}
    except Exception as e:  # noqa: BLE001
        return {"iid": iid, "arm": arm, "seed": seed, "passed": False, "note": f"error:{type(e).__name__}"}


def main():
    meta, iid_to_img = load_meta()
    runs = [json.loads(l) for l in open(f"{RES}/arms_traj.jsonl", encoding="utf-8")]

    out_path = f"{RES}/arms_traj_eval.jsonl"
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path, encoding="utf-8"):
            r = json.loads(l)
            done.add((r["iid"], r["arm"], r["seed"]))
    todo = [r for r in runs if (r["iid"], r["arm"], r["seed"]) not in done]
    print(f"resume: {len(done)} done, {len(todo)} todo, {WORKERS} workers", flush=True)

    lock = threading.Lock()
    n = [0]
    fh = open(out_path, "a", encoding="utf-8")

    def worker(rec):
        out = process(rec, meta, iid_to_img)
        with lock:
            fh.write(json.dumps(out) + "\n")
            fh.flush()
            n[0] += 1
            if n[0] % 40 == 0:
                print(f"  {n[0]}/{len(todo)} done", flush=True)
        return out

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        list(ex.map(worker, todo))
    fh.close()
    print(f"\nDONE. total done={len(done)+len(todo)}", flush=True)


if __name__ == "__main__":
    main()
