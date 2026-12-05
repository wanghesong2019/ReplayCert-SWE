#!/bin/bash
# Launch Qwen2.5-Coder-14B-Instruct-AWQ via vLLM (port 8030).
# fp8 KV cache halves KV memory so the 32K context fits a single 24G GPU.
set -u
MODEL_DIR=/root/models/Qwen2.5-Coder-14B-Instruct-AWQ
NAME=vllm-qwen25coder14b-awq

# 1) refuse to start if download is still in progress
if ls "$MODEL_DIR"/*.incomplete >/dev/null 2>&1; then
  echo "ERROR: model download incomplete (.incomplete present), not launching" >&2
  exit 1
fi

# 2) remove any stale container of the same name
docker rm -f "$NAME" 2>/dev/null || true

# 3) launch vLLM pinned to physical GPU 0
docker run -d --name "$NAME" \
  --gpus all \
  -e CUDA_VISIBLE_DEVICES=0 \
  -v "$MODEL_DIR:/model" \
  -p 8030:8000 \
  vllm/vllm-openai:v0.19.1 \
  --model /model \
  --served-model-name Qwen/Qwen2.5-Coder-14B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.85 \
  --kv-cache-dtype fp8 \
  --tensor-parallel-size 1 \
  --enforce-eager \
  --trust-remote-code \
  --max-num-seqs 8 --generation-config vllm

echo "launched $NAME, waiting for health..."

# 4) poll /health for up to 5 min
for i in $(seq 1 60); do
  sleep 5
  code=$(curl -s -o /dev/null -w '%{http_code}' http://localhost:8030/health 2>/dev/null || true)
  if [ "$code" = "200" ]; then
    echo "HEALTHY after $((i*5))s"
    curl -s http://localhost:8030/v1/models
    exit 0
  fi
  echo "waiting $((i*5))s (health=$code)..."
done

echo "TIMEOUT waiting for vLLM health" >&2
docker logs --tail 40 "$NAME"
exit 1
