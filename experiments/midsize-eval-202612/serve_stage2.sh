#!/usr/bin/env bash
# Stage 2 (DGX Spark GB10 / RunPod Blackwell-Hopper) vLLM launcher for promoted candidates.
#
# Usage:
#   ./experiments/midsize-eval-202612/serve_stage2.sh <model-id> [--dspark]
#
# Supported model-ids:
#   inkling-2-mini
#   nemotron-35-lightning-30b
#   gemma-4-26b-a4b, gemma-4-26b-a4b-nvfp4
#
# Environment overrides:
#   VLLM_IMAGE   (default: vllm/vllm-openai:latest — needs v0.35.0+ for Inkling-2-Mini & Nemotron-3.5)
#   PORT         (default: 30000)
#   HF_CACHE_DIR (default: $HOME/.cache/huggingface)
#   HF_ENDPOINT  (optional, e.g. https://hf-mirror.com on spark LAN)
#   GPU_MEM_UTIL (default: 0.85)
#   MAX_MODEL_LEN (default: 65536)
#   DRY_RUN=1    (print docker command without executing)

set -euo pipefail

MODEL_ID="${1:-}"
USE_DSPARK=0
if [[ "${2:-}" == "--dspark" ]]; then
  USE_DSPARK=1
fi

if [[ -z "$MODEL_ID" ]]; then
  echo "Usage: $0 <inkling-2-mini|nemotron-35-lightning-30b|gemma-4-26b-a4b|gemma-4-26b-a4b-nvfp4> [--dspark]" >&2
  exit 1
fi

VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:latest}"
PORT="${PORT:-30000}"
HF_CACHE_DIR="${HF_CACHE_DIR:-$HOME/.cache/huggingface}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
CONTAINER_NAME="stage2-${MODEL_ID}"

EXTRA_ARGS=()
case "$MODEL_ID" in
  inkling-2-mini)
    HF_REPO="thinkingmachines/Inkling-2-Mini"
    EXTRA_ARGS+=(
      --reasoning-parser inkling
      --enable-auto-tool-choice
      --tool-call-parser inkling
    )
    if [[ "$USE_DSPARK" -eq 1 ]]; then
      EXTRA_ARGS+=(
        --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
      )
    fi
    ;;
  nemotron-35-lightning-30b)
    HF_REPO="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4"
    EXTRA_ARGS+=(
      --mamba-backend flashinfer
      --mamba-cache-mode align
      --mamba-ssm-cache-dtype float16
      --enable-mamba-cache-stochastic-rounding
      --mamba-cache-philox-rounds 5
      --reasoning-parser nemotron_v3
      --tool-call-parser qwen3_coder
      --enable-auto-tool-choice
    )
    if [[ "$USE_DSPARK" -eq 1 ]]; then
      EXTRA_ARGS+=(
        --speculative-model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark
        --num-speculative-tokens 3
      )
    fi
    ;;
  gemma-4-26b-a4b|gemma-4-26b-a4b-nvfp4)
    HF_REPO="google/gemma-4-26B-A4B-it"
    if [[ "$MODEL_ID" == "gemma-4-26b-a4b-nvfp4" ]]; then
      HF_REPO="nvidia/Gemma-4-26B-A4B-NVFP4"
      EXTRA_ARGS+=(--reasoning-parser gemma4)
    fi
    EXTRA_ARGS+=(
      --enable-auto-tool-choice
      --tool-call-parser gemma4
    )
    ;;
  *)
    echo "Unknown model-id: $MODEL_ID" >&2
    exit 1
    ;;
esac

DOCKER_CMD=(
  docker run --rm --name "$CONTAINER_NAME"
  --gpus all
  --ipc=host
  --network=host
  -v "${HF_CACHE_DIR}:/root/.cache/huggingface"
)

if [[ -n "${HF_ENDPOINT:-}" ]]; then
  DOCKER_CMD+=(-e "HF_ENDPOINT=${HF_ENDPOINT}")
fi
if [[ -n "${HF_TOKEN:-}" ]]; then
  DOCKER_CMD+=(-e "HF_TOKEN=${HF_TOKEN}")
fi

DOCKER_CMD+=(
  "$VLLM_IMAGE"
  --model "$HF_REPO"
  --served-model-name "$HF_REPO"
  --host 127.0.0.1
  --port "$PORT"
  --tensor-parallel-size 1
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --enable-prefix-caching
  "${EXTRA_ARGS[@]}"
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' "${DOCKER_CMD[@]}"
  echo
  exit 0
fi

exec "${DOCKER_CMD[@]}"
