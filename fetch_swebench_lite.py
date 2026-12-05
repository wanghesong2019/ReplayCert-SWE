#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download SWE-bench Lite dataset -> swebench_lite.jsonl (one JSON per line).

Field set matches what killtest_v2.py / phase2_eval_v2.py expect:
  instance_id, repo, base_commit, problem_statement, patch, test_patch,
  FAIL_TO_PASS, PASS_TO_PASS

Usage:
  # China: set the HF mirror if huggingface.co is slow / blocked
  export HF_ENDPOINT=https://hf-mirror.com
  python3 fetch_swebench_lite.py [output_path]
"""
import json
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "swebench_lite.jsonl"

from datasets import load_dataset

ds = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")

with open(OUT, "w", encoding="utf-8") as f:
    for row in ds:
        rec = {
            "instance_id": row["instance_id"],
            "repo": row["repo"],
            "base_commit": row["base_commit"],
            "problem_statement": row["problem_statement"],
            "patch": row["patch"],
            "test_patch": row["test_patch"],
            "FAIL_TO_PASS": row["FAIL_TO_PASS"],
            "PASS_TO_PASS": row["PASS_TO_PASS"],
        }
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

print(f"[fetch_swebench_lite] wrote {len(ds)} instances -> {OUT}")
