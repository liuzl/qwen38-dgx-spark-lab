#!/usr/bin/env bash
set -euo pipefail

required=(MODEL MODEL_REVISION IMAGE HF_CACHE VLLM_CACHE LOG_DIR)
for name in "${required[@]}"; do
  if [[ -z "${!name:-}" ]]; then
    echo "missing required environment variable: $name" >&2
    exit 1
  fi
done

if [[ "$MODEL_REVISION" == REPLACE_* || "$IMAGE" == *REPLACE_* ]]; then
  echo "MODEL_REVISION and IMAGE must be pinned before launch" >&2
  exit 1
fi

container="${CONTAINER:-qwen38-a100-fp8}"
port="${PORT:-18103}"
served_model_name="${SERVED_MODEL_NAME:-qwen3.8-27b}"
adapter_dir="${ADAPTER_DIR:-}"
adapter_model_name="${ADAPTER_MODEL_NAME:-qwen3.8-27b-uncensored}"
dtype="${DTYPE:-auto}"
kv_cache_dtype="${KV_CACHE_DTYPE:-auto}"
linear_backend="${LINEAR_BACKEND:-auto}"
enforce_eager="${ENFORCE_EAGER:-1}"
language_model_only="${LANGUAGE_MODEL_ONLY:-1}"
limit_mm_per_prompt="${LIMIT_MM_PER_PROMPT:-}"
allowed_media_domains="${ALLOWED_MEDIA_DOMAINS:-}"
mm_processor_cache_gb="${MM_PROCESSOR_CACHE_GB:-1}"
mm_processor_kwargs="${MM_PROCESSOR_KWARGS:-}"
enable_prefix_caching="${ENABLE_PREFIX_CACHING:-1}"
enable_prompt_tokens_details="${ENABLE_PROMPT_TOKENS_DETAILS:-1}"
fingerprint_mode="${FINGERPRINT_MODE:-full}"
fingerprint_value="${FINGERPRINT_VALUE:-}"
docker_log_max_size="${DOCKER_LOG_MAX_SIZE:-20m}"
docker_log_max_file="${DOCKER_LOG_MAX_FILE:-5}"
enable_chunked_prefill="${ENABLE_CHUNKED_PREFILL:-1}"
kv_cache_bytes="${KV_CACHE_BYTES:-}"
restart_policy="${RESTART_POLICY:-no}"
speculative_config="${SPECULATIVE_CONFIG:-}"
max_model_len="${MAX_MODEL_LEN:-32768}"
max_num_seqs="${MAX_NUM_SEQS:-8}"
max_num_batched_tokens="${MAX_NUM_BATCHED_TOKENS:-8192}"
gpu_memory_utilization="${GPU_MEMORY_UTILIZATION:-0.90}"
max_cudagraph_capture_size="${MAX_CUDAGRAPH_CAPTURE_SIZE:-}"
docker_api_version="${DOCKER_API_VERSION:-}"
# Space-separated NAME=VALUE pairs passed into the container, e.g. experimental
# runtime toggles such as VLLM_USE_V2_MODEL_RUNNER=1.
extra_docker_env="${EXTRA_DOCKER_ENV:-}"
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

mkdir -p "$HF_CACHE" "$VLLM_CACHE" "$LOG_DIR"

docker_args=(docker)
mount_args=()
extra_env_args=()
for pair in $extra_docker_env; do
  extra_env_args+=(-e "$pair")
done
if [[ -n "$docker_api_version" ]]; then
  export DOCKER_API_VERSION="$docker_api_version"
fi
if [[ -n "$adapter_dir" ]]; then
  if [[ ! -d "$adapter_dir" ]]; then
    echo "ADAPTER_DIR does not exist: $adapter_dir" >&2
    exit 1
  fi
  mount_args+=(-v "$adapter_dir:/adapter:ro")
fi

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

if [[ -n "${CUTE_ADAPTER_DIR:-}" && -z "$adapter_dir" ]]; then
  echo "CUTE_ADAPTER_DIR requires ADAPTER_DIR" >&2
  exit 1
fi
mount_args+=("${cute_mount[@]}")

engine_args=(
  "$MODEL"
  --revision "$MODEL_REVISION"
  --served-model-name "$served_model_name"
  --host 127.0.0.1
  --port "$port"
  --dtype "$dtype"
  --kv-cache-dtype "$kv_cache_dtype"
  --linear-backend "$linear_backend"
  --max-model-len "$max_model_len"
  --gpu-memory-utilization "$gpu_memory_utilization"
  --max-num-seqs "$max_num_seqs"
  --max-num-batched-tokens "$max_num_batched_tokens"
  --reasoning-parser qwen3
  --enable-auto-tool-choice
  --tool-call-parser qwen3_coder
  --mm-encoder-tp-mode data
  --default-chat-template-kwargs '{"enable_thinking":false}'
)
if [[ "$enforce_eager" == 1 ]]; then
  engine_args+=(--enforce-eager)
elif [[ "$enforce_eager" != 0 ]]; then
  echo "ENFORCE_EAGER must be 0 or 1" >&2
  exit 1
fi
if [[ "$language_model_only" == 1 ]]; then
  engine_args+=(--language-model-only)
elif [[ "$language_model_only" == 0 ]]; then
  if [[ -z "$limit_mm_per_prompt" ]]; then
    echo "LIMIT_MM_PER_PROMPT is required when LANGUAGE_MODEL_ONLY=0" >&2
    exit 1
  fi
  engine_args+=(
    --limit-mm-per-prompt "$limit_mm_per_prompt"
    --mm-processor-cache-gb "$mm_processor_cache_gb"
  )
  if [[ -n "$mm_processor_kwargs" ]]; then
    engine_args+=(--mm-processor-kwargs "$mm_processor_kwargs")
  fi
  if [[ -n "$allowed_media_domains" ]]; then
    read -r -a media_domains <<<"$allowed_media_domains"
    engine_args+=(--allowed-media-domains "${media_domains[@]}")
  fi
else
  echo "LANGUAGE_MODEL_ONLY must be 0 or 1" >&2
  exit 1
fi
if [[ "$enable_prefix_caching" == 1 ]]; then
  engine_args+=(--enable-prefix-caching)
elif [[ "$enable_prefix_caching" == 0 ]]; then
  engine_args+=(--no-enable-prefix-caching)
else
  echo "ENABLE_PREFIX_CACHING must be 0 or 1" >&2
  exit 1
fi
if [[ "$enable_chunked_prefill" == 1 ]]; then
  engine_args+=(--enable-chunked-prefill)
elif [[ "$enable_chunked_prefill" == 0 ]]; then
  engine_args+=(--no-enable-chunked-prefill)
else
  echo "ENABLE_CHUNKED_PREFILL must be 0 or 1" >&2
  exit 1
fi
if [[ "$enable_prompt_tokens_details" == 1 ]]; then
  engine_args+=(--enable-prompt-tokens-details)
elif [[ "$enable_prompt_tokens_details" == 0 ]]; then
  engine_args+=(--no-enable-prompt-tokens-details)
else
  echo "ENABLE_PROMPT_TOKENS_DETAILS must be 0 or 1" >&2
  exit 1
fi
case "$fingerprint_mode" in
  full|hash|none) ;;
  custom)
    if [[ -z "$fingerprint_value" ]]; then
      echo "FINGERPRINT_VALUE is required when FINGERPRINT_MODE=custom" >&2
      exit 1
    fi
    engine_args+=(--fingerprint-value "$fingerprint_value")
    ;;
  *) echo "FINGERPRINT_MODE must be full, hash, custom or none" >&2; exit 1 ;;
esac
engine_args+=(--fingerprint-mode "$fingerprint_mode")
if [[ -n "$kv_cache_bytes" ]]; then
  engine_args+=(--kv-cache-memory-bytes "$kv_cache_bytes")
fi
if [[ -n "$speculative_config" ]]; then
  engine_args+=(--speculative-config "$speculative_config")
fi
if [[ -n "$max_cudagraph_capture_size" ]]; then
  engine_args+=(--compilation-config "{\"max_cudagraph_capture_size\": $max_cudagraph_capture_size}")
fi
if [[ -n "$adapter_dir" ]]; then
  engine_args+=(
    --enable-lora
    --max-loras "$max_loras"
    --max-lora-rank "$max_lora_rank"
    --lora-dtype bfloat16
    --lora-modules "$adapter_model_name=/adapter" "${cute_model_args[@]}"
  )
fi

# Optional structured request audit; implementation is mounted from this repo.
if [[ "${ENABLE_REQUEST_AUDIT:-0}" == 1 ]]; then
  : "${AUDIT_DIR:?AUDIT_DIR is required when ENABLE_REQUEST_AUDIT=1}"
  mkdir -p "$AUDIT_DIR"
  mount_args+=(-v "$AUDIT_DIR:/audit")
  extra_env_args+=(-e PYTHONPATH=/lab/panel -e AUDIT_DB=/audit/requests.db
    -e "AUDIT_RETENTION_DAYS=${AUDIT_RETENTION_DAYS:-7}")
  engine_args+=(--middleware request_audit.RequestAuditMiddleware
    --enable-force-include-usage --enable-per-request-metrics)
fi

"${docker_args[@]}" rm -f "$container" >/dev/null 2>&1 || true
"${docker_args[@]}" run -d \
  --name "$container" \
  --gpus all \
  --ipc=host \
  --network host \
  --restart "$restart_policy" \
  --log-driver json-file \
  --log-opt "max-size=$docker_log_max_size" \
  --log-opt "max-file=$docker_log_max_file" \
  --health-cmd "curl -fsS http://127.0.0.1:$port/health >/dev/null || exit 1" \
  --health-interval 30s \
  --health-timeout 5s \
  --health-retries 3 \
  --health-start-period 15m \
  -e HF_HOME=/hf-cache \
  -e VLLM_CACHE_ROOT=/vllm-cache \
  -v "$HF_CACHE:/hf-cache" \
  -v "$VLLM_CACHE:/vllm-cache" \
  -v "$LOG_DIR:/run-logs" \
  -v "$repo_dir:/lab:ro" \
  "${mount_args[@]}" \
  "${extra_env_args[@]}" \
  "$IMAGE" \
  "${engine_args[@]}" \
  >"$LOG_DIR/${container}.launch.log"

echo "started $container on 127.0.0.1:$port"
