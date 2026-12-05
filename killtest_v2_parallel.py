#!/usr/bin/env python3
# Parallel batch1 (arms) — mirrors v3_traj thread-pool structure, reusing
# killtest_v2 functions. Produces identical {iid,arm,seed,exit_status,patch}
# records to arms.jsonl, but with TRAJ_WORKERS concurrent runs.
import json, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/root/failure-replay")
import killtest_v2 as k2

WORKERS = int(os.environ.get("TRAJ_WORKERS", "10"))
OUT = "/root/failure-replay/killtest_v2/arms.jsonl"
N_INST = 39
S = 5


def run_arm_parallel(iid, arm, seed, prob, mem_block, sys_t, inst_t, image, retries=2):
    model = k2.make_model(seed)
    for attempt in range(retries + 1):
        try:
            status, diff = k2._run_once(model, image, iid, arm, seed, prob, mem_block, sys_t, inst_t)
        except Exception as e:
            status, diff = "EXC %s: %s" % (type(e).__name__, e), ""
        if attempt < retries and "TimeoutExpired" in status:
            time.sleep(10)
            continue
        break
    return {"iid": iid, "arm": arm, "seed": seed, "exit_status": status, "patch": diff}


def main():
    sys_t, inst_t = k2.load_templates()
    meta, iid_to_img = k2.load_meta()
    pytest_iids = k2.diverse_pytest_iids(meta, iid_to_img)
    test_iids = pytest_iids[:N_INST]

    bank = [{"iid": i, "repo": meta[i]["repo"], "problem": meta[i]["problem_statement"],
             "patch": meta[i]["patch"]} for i in iid_to_img]

    done = set()
    if os.path.exists(OUT):
        for l in open(OUT, encoding="utf-8"):
            l = l.strip()
            if l:
                r = json.loads(l)
                done.add((r["iid"], r["arm"], r["seed"]))

    tasks = []
    for iid in test_iids:
        image = iid_to_img[iid]
        if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode != 0:
            continue
        prob = meta[iid]["problem_statement"][:k2.PROB_MAX_CHARS]
        topk = k2.retrieve(prob, meta[iid]["repo"], bank, 2, exclude=iid)
        arms = [("A_no_mem", ""), ("B_full_mem", k2.format_memories(topk))]
        for j in range(len(topk)):
            reduced = topk[:j] + topk[j + 1:]
            arms.append(("C_loo_%d" % j, k2.format_memories(reduced)))
        for arm, mem in arms:
            for s in range(S):
                if (iid, arm, s) not in done:
                    tasks.append((iid, arm, s, prob, mem, sys_t, inst_t, image))

    print("ARMS parallel: %d tasks x %d workers -> %s" % (len(tasks), WORKERS, OUT), flush=True)
    lock = threading.Lock()
    n = [0]

    def worker(t):
        iid, arm, s, prob, mem, sys_t, inst_t, image = t
        rec = run_arm_parallel(iid, arm, s, prob, mem, sys_t, inst_t, image)
        with lock:
            with open(OUT, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n[0] += 1
            if n[0] % 20 == 0:
                print("  %d/%d done" % (n[0], len(tasks)), flush=True)
        return rec

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        list(ex.map(worker, tasks))
    print("DONE -> %s" % OUT, flush=True)


if __name__ == "__main__":
    main()
