#!/bin/bash
# Mirage reproduction: phase-2 onward master orchestration.
# Waits for batch2 rollout to finish, then chains: batch2 eval -> batch1 rollout
# -> batch1 eval -> strong probe -> strong eval -> analysis.
set -u
cd /root/failure-replay
export TRAJ_WORKERS=10
export EVAL_WORKERS=6
LOG=/root/phase2_master.log
exec >> "$LOG" 2>&1

echo "[$(date +%T)] master start: wait for batch2 rollout (arms_traj.jsonl >= 780)"

# Step 0: wait for batch2 rollout (driven by run_rollout_loop.sh) to reach 780
while true; do
  n=$(wc -l < killtest_v2/arms_traj.jsonl 2>/dev/null || echo 0)
  if [ "$n" -ge 780 ]; then
    echo "[$(date +%T)] batch2 rollout done: $n runs"
    break
  fi
  sleep 60
done

# Step 1: batch2 eval (arms_traj.jsonl -> arms_traj_eval.jsonl)
echo "[$(date +%T)] batch2 eval start"
/root/venv/bin/python3 phase2_eval_v4.py
echo "[$(date +%T)] batch2 eval done"

# Step 2: batch1 rollout (arms.jsonl, 780 runs). Loop until all done + resume-safe.
echo "[$(date +%T)] batch1 rollout start"
while true; do
  /root/venv/bin/python3 killtest_v2.py arms 39 5
  n=$(wc -l < killtest_v2/arms.jsonl 2>/dev/null || echo 0)
  if [ "$n" -ge 780 ]; then
    echo "[$(date +%T)] batch1 rollout done: $n runs"
    break
  fi
  echo "[$(date +%T)] batch1 at $n runs, continuing"
  sleep 30
done

# Step 3: batch1 eval (arms.jsonl -> arms_eval.jsonl, parallel)
echo "[$(date +%T)] batch1 eval start"
/root/venv/bin/python3 phase2_eval_b1.py
echo "[$(date +%T)] batch1 eval done"

# Step 4: strong probe (arms_strong.jsonl, ~90 runs via dashscope)
echo "[$(date +%T)] strong probe start"
/root/venv/bin/python3 killtest_v3_strong.py
echo "[$(date +%T)] strong probe done"

# Step 5: strong eval (arms_strong.jsonl -> arms_strong_eval.jsonl)
echo "[$(date +%T)] strong eval start"
/root/venv/bin/python3 eval_strong.py
echo "[$(date +%T)] strong eval done"

# Step 6: analysis
echo "[$(date +%T)] analysis start"
/root/venv/bin/python3 analyze_strong.py > analysis_strong.txt 2>&1
/root/venv/bin/python3 compute_cis.py > compute_cis.txt 2>&1
echo "[$(date +%T)] analysis done"

echo "[$(date +%T)] ALL_PHASES_DONE"
