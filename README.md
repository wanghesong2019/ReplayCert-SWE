# ReplayCert-SWE

**ReplayCert-SWE** is an executable replay-certificate benchmark and protocol for
causal memory attribution in coding agents. It operationalizes the leave-one-out
(LOO) counterfactual recommended by prior position work as a *four-arm* design and
uses it to audit whether memory utility can be predicted without execution.

This repository accompanies the paper *"The Mirage of Memory Attribution in Coding
Agents: Replay Certificates, Statistical Pitfalls, and Surrogate Failures"*.
It contains the full reproduction code; the rollout/evaluation data are released
separately (see *Data* below).

## What it measures

For each test issue and each of `K=2` retrieved cross-issue memories, we re-execute
the agent under four arms:

- `A` — no memory (baseline);
- `B` — both memories injected;
- `C_loo_0` — memory 0 removed (only memory 1 injected);
- `C_loo_1` — memory 1 removed (only memory 0 injected);

and define the causal effect of memory `j` as `eff_j = Pass(B) - Pass(C_loo_j)`.

**Scale:** 39 SWE-bench Lite instances (pytest-format) spanning 10 repositories,
4 arms × 5 seeds × 2 independent batches = 1,560 LOO rollouts, plus 90 cross-scale
probes with Qwen-max as the backbone → **1,650 executable Docker rollouts** in total.

> Note: the balanced "4 per repo" subset contains 39 (not 40) instances because
> `pallets/flask` has only 3 test-split instances in SWE-bench Lite.

## Setup

- GPU: 1× 24 GB (A10 / 3090 / 4090); 14B AWQ + fp8 KV + 32K context ≈ 14 GB VRAM.
- Ubuntu 20.04/22.04/24.04 x86_64 with Docker + nvidia-container-toolkit.
- `bash setup_env.sh` installs Docker, the NVIDIA runtime, and texlive on a fresh box.

```bash
python3 -m venv ~/venv && source ~/venv/bin/activate
pip install -r requirements.txt
```

Scripts hardcode the working directory `/root/failure-replay`; create it and place
the data assets there:

```bash
mkdir -p /root/failure-replay/killtest_v2
```

## Data assets

| Asset | Source |
|---|---|
| `swebench_lite.jsonl` | `python3 fetch_swebench_lite.py swebench_lite.jsonl` (SWE-bench Lite) |
| `cached_image_map.json` | `python3 map_cached_images.py --pull` (image names + pull) |
| `Qwen2.5-Coder-14B-Instruct-AWQ` | ModelScope / HF (~9.4 GB) |
| rollouts + evals + labels | released dataset (HF), or re-run below |

## vLLM

```bash
bash launch_qwen25coder14b_awq.sh   # port 8030
```

Key flags: `--served-model-name Qwen/Qwen2.5-Coder-14B-Instruct` (no `openai/`
prefix), `--kv-cache-dtype fp8`, `--max-model-len 32768`,
`--gpu-memory-utilization 0.85`, `--generation-config vllm`.

## Rollout

```bash
cd /root/failure-replay
# batch 1 (arms.jsonl) — 4 arms × 39 instances × 5 seeds
TRAJ_WORKERS=10 python3 killtest_v2_parallel.py     # or killtest_v2.py (sequential)
# batch 2 (arms_traj.jsonl) — full trajectories
python3 killtest_v3_traj.py
# cross-scale probe (arms_strong.jsonl) — requires /root/.dashscope.key
python3 killtest_v3_strong.py
```

## Evaluation

```bash
python3 phase2_eval_b1.py      # arms.jsonl        -> arms_eval.jsonl
python3 phase2_eval_v4.py      # arms_traj.jsonl   -> arms_traj_eval.jsonl
python3 eval_strong.py         # arms_strong.jsonl -> arms_strong_eval.jsonl
```

## Analysis

```bash
python3 stage2a_features.py        # stage2a_features.json (del_ratio etc.)
python3 stage2b_traj_features.py   # stage2b_traj_features.json
python3 stage2c_probe.py           # killtest_v2/step1_probes.jsonl (needs vLLM)
python3 stage2c_analyze.py         # stage2c_hijack.json
python3 stage1_relevance.py        # Jaccard surrogate correlation
python3 stage1_llmjudge.py         # 14B judge (abstain)
python3 stage1_llmjudge_forced.py  # 14B judge (forced)
python3 stage1_llmjudge_qwenmax.py # Qwen-max judge (forced, dashscope)
python3 stage1_llmjudge_qwenmax_rating.py
python3 check_testretest.py        # cross-batch kappa
python3 gemini_verify_v2.py        # memory split + LOSO oracle + permutation
python3 check_delratio_confound.py
python3 compute_cis.py             # bootstrap CIs
python3 recompute_new_labels.py    # final synthesis
python3 analyze_strong.py          # cross-scale probe analysis
python3 plot_fig1.py; python3 plot_fig2.py; python3 plot_strong_scatter.py
```

## Known pitfalls (baked into the protocol)

1. **Self-leakage** — the memory bank must exclude the current instance's gold patch.
2. **Observation truncation** — single `cat`/`pytest` outputs reach >10k tokens;
   `TruncatingModel` truncates observations to 3,000 chars.
3. **Regression-to-the-mean** — split-seed estimation decouples difficulty (seeds
   0–1) from effect (seeds 2–4).
4. **fp8 same-seed cross-batch correlation** — the two batches are not strictly
   i.i.d.; pooled `S=10` has effective sample size ≈ 6.5–7.0.

## Data & license

Code: MIT. Data (rollouts, trajectory logs, LOO labels, surrogate outputs):
CC-BY 4.0, released on Hugging Face (see the paper's Data Release section).
