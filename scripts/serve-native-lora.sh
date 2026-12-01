#!/usr/bin/env bash
set -euo pipefail

# Speculative decoding: mtp (default; the checkpoint's own MTP head, stock image),
# dflash (deprecated external DFlash2 draft in DRAFT_DIR, needs the patched image), or none.
speculative_method="${SPECULATIVE_METHOD:-mtp}"
num_speculative_tokens="${NUM_SPECULATIVE_TOKENS:-7}"
case "$speculative_method" in
  dflash) required=(MODEL_DIR DRAFT_DIR ADAPTER_DIR CACHE_DIR) ;;
  mtp|none) required=(MODEL_DIR ADAPTER_DIR CACHE_DIR) ;;
  *) echo "SPECULATIVE_METHOD must be dflash, mtp or none" >&2; exit 1 ;;
esac
for name in "${required[@]}"; do
  if [[ -z "${!name:-}" ]]; then
    echo "missing required environment variable: $name" >&2
    exit 1
  fi
  if [[ ! -e "${!name}" ]]; then
    echo "$name does not exist: ${!name}" >&2
    exit 1
  fi
done

default_image="vllm/vllm-openai:v0.29.0"
if [[ "$speculative_method" == "dflash" ]]; then
  default_image="qwen38-vllm-dflash2:lab"
fi
image="${IMAGE:-$default_image}"
container="${CONTAINER:-qwen38-vllm-native-lora}"
port="${PORT:-18102}"
max_model_len="${MAX_MODEL_LEN:-131072}"
kv_cache_bytes="${KV_CACHE_BYTES:-17179869184}"
max_num_seqs="${MAX_NUM_SEQS:-10}"
max_num_batched_tokens="${MAX_NUM_BATCHED_TOKENS:-16384}"
base_model_name="${BASE_MODEL_NAME:-qwen3.8-27b}"
adapter_model_name="${ADAPTER_MODEL_NAME:-qwen3.8-27b-uncensored}"
retention_interval="${PREFIX_CACHE_RETENTION_INTERVAL:-1648}"
# vLLM v0.28.0 reads the retention interval only from the environment; the
# --prefix-cache-retention-interval flag exists in the pinned nightly and v0.29+.
retention_mode="${PREFIX_CACHE_RETENTION_MODE:-cli}"
retention_env=()
retention_arg=()
case "$retention_mode" in
  cli) retention_arg=(--prefix-cache-retention-interval "$retention_interval") ;;
  env) retention_env=(-e "VLLM_PREFIX_CACHE_RETENTION_INTERVAL=$retention_interval") ;;
  *) echo "PREFIX_CACHE_RETENTION_MODE must be cli or env" >&2; exit 1 ;;
esac

# Usage metadata: report cached prompt tokens (usage.prompt_tokens_details) and an
# opaque deployment ID as system_fingerprint, matching serve-a100.sh.
enable_prompt_tokens_details="${ENABLE_PROMPT_TOKENS_DETAILS:-1}"
fingerprint_mode="${FINGERPRINT_MODE:-}"
fingerprint_value="${FINGERPRINT_VALUE:-}"
usage_args=()
media_args=()
# Optional explicit multimodal serving budget. Keep defaults for old lab profiles.
if [[ -n "${LIMIT_MM_PER_PROMPT:-}" ]]; then
  media_args+=(--limit-mm-per-prompt "$LIMIT_MM_PER_PROMPT")
fi
if [[ -n "${MM_PROCESSOR_KWARGS:-}" ]]; then
  media_args+=(--mm-processor-kwargs "$MM_PROCESSOR_KWARGS")
fi
if [[ -n "${MM_PROCESSOR_CACHE_GB:-}" ]]; then
  media_args+=(--mm-processor-cache-gb "$MM_PROCESSOR_CACHE_GB")
fi
if [[ -n "${ALLOWED_MEDIA_DOMAINS:-}" ]]; then
  read -r -a media_domains <<<"$ALLOWED_MEDIA_DOMAINS"
  media_args+=(--allowed-media-domains "${media_domains[@]}")
fi
case "$enable_prompt_tokens_details" in
  1) usage_args+=(--enable-prompt-tokens-details) ;;
  0) usage_args+=(--no-enable-prompt-tokens-details) ;;
  *) echo "ENABLE_PROMPT_TOKENS_DETAILS must be 0 or 1" >&2; exit 1 ;;
esac
case "$fingerprint_mode" in
  "") ;;
  full|hash|none) usage_args+=(--fingerprint-mode "$fingerprint_mode") ;;
  custom)
    if [[ -z "$fingerprint_value" ]]; then
      echo "FINGERPRINT_VALUE is required when FINGERPRINT_MODE=custom" >&2
      exit 1
    fi
    usage_args+=(--fingerprint-mode custom --fingerprint-value "$fingerprint_value")
    ;;
  *) echo "FINGERPRINT_MODE must be full, hash, custom or none" >&2; exit 1 ;;
esac

spec_mount=()
spec_args=()
case "$speculative_method" in
  dflash)
    spec_mount=(-v "$DRAFT_DIR:/draft:ro")
    spec_args=(--speculative-config "{\"method\":\"dflash\",\"model\":\"/draft\",\"num_speculative_tokens\":$num_speculative_tokens,\"draft_tensor_parallel_size\":1,\"draft_sample_method\":\"probabilistic\"}")
    ;;
  mtp) spec_args=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$num_speculative_tokens}") ;;
  none) ;;
esac

# Optional checkpoint-qualified CuteHuman merge. Verify before replacing a container.
cute_mount=()
cute_model_args=()
max_loras=1
max_lora_rank=1
if [[ -n "${CUTE_ADAPTER_DIR:-}" ]]; then
  : "${CUTE_ADAPTER_SHA256:?CUTE_ADAPTER_SHA256 is required with CUTE_ADAPTER_DIR}"
  [[ -f "$CUTE_ADAPTER_DIR/adapter_config.json" ]] || { echo "missing cute adapter config" >&2; exit 1; }
  printf '%s  %s\n' "$CUTE_ADAPTER_SHA256" "$CUTE_ADAPTER_DIR/adapter_model.safetensors" | sha256sum -c - >/dev/null
  cute_mount=(-v "$CUTE_ADAPTER_DIR:/adapter-cute:ro")
  cute_model_args=(qwen3.8-27b-cute=/adapter-cute)
  max_loras=2
  max_lora_rank=32
fi

mkdir -p "$CACHE_DIR/flashinfer" "$CACHE_DIR/prob-k7-native-lora"

docker rm -f "$container" >/dev/null 2>&1 || true
docker run -d \
  --name "$container" \
  --gpus all \
  --ipc=host \
  --network host \
  --restart unless-stopped \
  --health-cmd "curl -fsS http://127.0.0.1:$port/health >/dev/null || exit 1" \
  --health-interval 30s \
  --health-timeout 5s \
  --health-retries 3 \
  --health-start-period 8m \
  -e VLLM_CACHE_ROOT=/vllm-cache/prob-k7-native-lora \
  -e VLLM_MARLIN_USE_ATOMIC_ADD=1 \
  "${retention_env[@]}" \
  -v "$MODEL_DIR:/model:ro" \
  "${spec_mount[@]}" \
  -v "$ADAPTER_DIR:/adapter:ro" \
  "${cute_mount[@]}" \
  -v "$CACHE_DIR:/vllm-cache" \
  -v "$CACHE_DIR/flashinfer:/root/.cache/flashinfer" \
  "$image" \
  --model /model \
  --served-model-name "$base_model_name" \
  --host 0.0.0.0 \
  --port "$port" \
  --max-model-len "$max_model_len" \
  --gpu-memory-utilization 0.50 \
  --kv-cache-memory-bytes "$kv_cache_bytes" \
  --max-num-seqs "$max_num_seqs" \
  --max-num-batched-tokens "$max_num_batched_tokens" \
  "${media_args[@]}" \
  --enable-prefix-caching \
  "${retention_arg[@]}" \
  --enable-chunked-prefill \
  --kv-cache-dtype fp8_e4m3 \
  --no-enable-flashinfer-autotune \
  --trust-remote-code \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_xml \
  --enable-auto-tool-choice \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  "${usage_args[@]}" \
  --enable-lora \
  --max-loras "$max_loras" \
  --max-lora-rank "$max_lora_rank" \
  --lora-dtype bfloat16 \
  --lora-modules "$adapter_model_name=/adapter" "${cute_model_args[@]}" \
  "${spec_args[@]}"

echo "started $container on :$port"
