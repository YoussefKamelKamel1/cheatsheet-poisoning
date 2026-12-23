#!/usr/bin/env bash
# Serve a local model behind an OpenAI-compatible endpoint (Linux / WSL2 only; vLLM has no native Windows build).
# On native Windows use Ollama instead (`ollama serve`, endpoint http://localhost:11434/v1) and set
# llm.backend / llm.base_url in configs/base.yaml.
#
# Usage: bash scripts/serve_vllm.sh <hf-model-id> [max-model-len]
set -euo pipefail
MODEL="${1:?usage: serve_vllm.sh <hf-model-id> [max-model-len]}"
MAXLEN="${2:-16384}"
exec vllm serve "$MODEL" \
  --port 8000 \
  --max-model-len "$MAXLEN" \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.90
