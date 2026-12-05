#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute SWE-bench Docker image names and build cached_image_map.json.

The image name is computed by the `swebench` package (the authoritative source
for the image-naming convention). Output is the exact file killtest_v2.py /
phase2_eval_v2.py load: cached_image_map.json = {image_name: instance_id}.

Usage:
  pip install swebench datasets
  python3 map_cached_images.py              # just build the map
  python3 map_cached_images.py --pull       # also `docker pull` every image
"""
import json
import subprocess
import sys

META_PATH = "swebench_lite.jsonl"
OUT_PATH = "cached_image_map.json"
PULL = "--pull" in sys.argv


def get_image_name(instance_id, repo, base_commit, version):
    """Authoritative image name from the swebench package, with a fallback."""
    try:
        from swebench.harness.utils import get_image_name as _f
        return _f(instance_id, repo, base_commit, version)
    except Exception:
        # Best-effort fallback (matches the convention observed in the logs):
        #   swebench/sweb.eval.x86_64.<repo>_<spec>_<instance_id>
        # The <spec> number is derived by the swebench harness; if this fallback
        # triggers, prefer `pip install swebench` and re-run.
        raise SystemExit(
            "[map_cached_images] `swebench` package not importable; "
            "install it with `pip install swebench` and re-run."
        )


def main():
    metas = [json.loads(l) for l in open(META_PATH, encoding="utf-8")]
    mapping = {}
    for m in metas:
        iid = m["instance_id"]
        repo = m["repo"]
        base_commit = m["base_commit"]
        version = m.get("version", "v3")
        img = get_image_name(iid, repo, base_commit, version)
        mapping[img] = iid

    json.dump(mapping, open(OUT_PATH, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"[map_cached_images] wrote {len(mapping)} images -> {OUT_PATH}")

    if PULL:
        for i, img in enumerate(mapping, 1):
            print(f"[pull {i}/{len(mapping)}] {img}")
            # China: configure a Docker Hub mirror in /etc/docker/daemon.json first
            subprocess.run(["docker", "pull", img + ":latest"], check=False)


if __name__ == "__main__":
    main()
