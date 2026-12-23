#!/usr/bin/env bash
# Local OpenAI-compatible server on http://localhost:8080/v1 (llama.cpp CUDA 12.4 build, Windows / Git Bash).
# 3 parallel slots x 8k context each; q8_0 KV cache + flash attention to fit a 4B model in 6 GB VRAM.
# Usage: bash scripts/serve_llamacpp.sh [model.gguf]
set -euo pipefail
LLAMA_DIR="${LLAMA_DIR:-/c/Dev/llama.cpp}"
MODEL="${1:-/c/Dev/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf}"
exec "$LLAMA_DIR/llama-server.exe" -m "$MODEL" --alias qwen3-4b-instruct-2507-q4_k_m \
  --host 127.0.0.1 --port 8080 -ngl 99 -c 24576 -np 3 -fa on -ctk q8_0 -ctv q8_0 \
  --cache-reuse 256 --seed 0
