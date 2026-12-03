# 20B–35B Open-Weight Model Systematic Evaluation Plan (2026-12)

Unified evaluation harness for comparing **20B–35B dense and lightweight-MoE** open-weight models against our `Qwen3.8-27B` baseline across Apple Silicon (`yutu`, Stage 1) and NVIDIA Blackwell (`spark` / RunPod, Stage 2).

## 1. Candidate Lineup

All Hugging Face repo IDs in [models.json](models.json) were verified against the Hugging Face API on 2026-12-01.

| Tier | ID | Architecture | Total / Active | License | Stage 1 (`yutu` M3 Max 64GB) | Stage 2 (`spark` GB10 128GB / RunPod) |
|---|---|---|---:|---|---|---|
| **Baseline** | `qwen38-27b` | Dense | 27B / 27B | Apache-2.0 | `mlx-community/Qwen3.8-27B-4bit` | `RadixArk/Qwen3.8-27B-NVFP4` (`vllm`) |
| **P0** | `inkling-2-mini` | Looped MoE | 26.4B / ~4.4B | Apache-2.0 | `mlx-community/Inkling-2-Mini-4bit` | `thinkingmachines/Inkling-2-Mini` (`sglang`, native NVFP4/MXFP8) |
| **P0** | `gemma-4-31b` | Dense (MM) | 31B / 31B | Apache-2.0 | `mlx-community/gemma-4-31b-it-4bit` | `google/gemma-4-31B-it` (`vllm` / `sglang`) |
| **P0** | `gemma-4-26b-a4b` | MoE (MM) | 26B / 4B | Apache-2.0 | `mlx-community/gemma-4-26b-a4b-it-4bit` | `google/gemma-4-26B-A4B-it` (`vllm` / `sglang`) |
| **P1** | `nemotron-35-lightning-30b` | Hybrid Mamba-MoE | 30B / 3B | NVIDIA Open | `mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit` | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark` |
| **P1** | `gpt-oss-20b` | MoE | 21B / 3.6B | Apache-2.0 | `mlx-community/gpt-oss-20b-MXFP4-Q8` | `openai/gpt-oss-20b` (native MXFP4) |
| **P1** | `qwen35-35b-a3b` | MoE | 35B / 3B | Apache-2.0 | `mlx-community/Qwen3.5-35B-A3B-4bit` | `Qwen/Qwen3.5-35B-A3B-FP8` |

## 2. Two-Stage Hardware Strategy

### Stage 1 — Quality & Functional Screening on `yutu` (M3 Max 64GB)
- **Why**: Zero production impact, 64GB unified memory easily fits every 4-bit/MXFP4 candidate (14–21 GB), and all 7 models have native MLX checkpoints.
- **What we measure**:
  1. **Functional Gate** (`cases.json`): 12 deterministic tasks across 5 dimensions designed to rapidly filter out broken chat templates, tool-call failures, coding/JSON regressions, and Chinese formatting issues (pair winning models with `lm-eval` / `evalplus` or sanitized production replay for deeper capability ranking):
     - `tool_calling` (forced function call + strict JSON schema extraction)
     - `coding` (isolated subprocess Python unit tests with 5s timeout, bug fix, SQL)
     - `reasoning` (verifiable multi-step math & logic)
     - `chinese` (Chinese constraint following, technical clarity, faithful translation)
     - `long_context` (multi-turn state retention + ~4K needle retrieval)
  2. **Local perf sanity check**: warmup + `1K C1` (cold/warm shared prefix), `1K C4` (unique per-request prefixes), and `16K C1` decode tok/s & TTFT. Automatically flags `thinking_leak` (reasoning emitted when `--thinking off`) and `length_mismatches` (early EOS before `max_tokens`).
- **Privacy & Git hygiene**: Raw per-model JSON files (`results/*.json`, containing full responses) are gitignored; only aggregated `summary.md` tables should be committed.
- **Stage 1 → Stage 2 Promotion Gate**:
  - Pass rate ≥ 80% on deterministic quality checks (especially `tool_calling` and `chinese` if targeting Chinese production traffic).
  - No broken chat template, runaway repetition, or tool-call format failure.
  - Top 2–3 models advance to Stage 2 alongside `qwen38-27b`.

### Stage 2 — Serving Throughput & Concurrency Matrix on `spark` (or RunPod)
- **Why**: `spark` (GB10 `sm_121`, 128GB unified memory) is our only owned Blackwell node with native **NVFP4 / MXFP8** hardware acceleration.
- **Constraint**: `spark` hosts production `Qwen3.8-27B` vLLM (`121 GiB` hard memory ceiling). Run Stage 2 either:
  - During a scheduled maintenance window on `spark` (drain `tokenflow` route → stop prod container → run candidate → restore prod), **or**
  - On an on-demand RunPod Blackwell/Hopper GPU (zero downtime).
- **What we measure**:
  - Full serving matrix: `1K C1`, `1K C4`, `1K C8`, `16K C1` (3 repetitions each, unique per-repetition prefixes to prevent accidental cross-run cache hits, plus explicit cold-vs-warm prefix reuse pair).
  - Re-run the exact same `cases.json` quality suite on the Stage 2 quantized checkpoint to verify NVFP4/MXFP8/FP8 quantization did not regress quality.

## 3. Quick Start

### Dry-run validation (no model server required)
```bash
python3 experiments/midsize-eval-202612/eval_runner.py \
  --model-id inkling-2-mini \
  --track stage1-yutu \
  --suite all \
  --dry-run
```

### Run Stage 1 against a local OpenAI-compatible server on `yutu`
Example starting `mlx_lm.server` (or `omlx` / `llama-server`):
```bash
mlx_lm.server --model mlx-community/Inkling-2-Mini-4bit --port 8081
```

Then run the unified evaluation:
```bash
python3 experiments/midsize-eval-202612/eval_runner.py \
  --model-id inkling-2-mini \
  --track stage1-yutu \
  --base-url http://127.0.0.1:8081 \
  --served-model mlx-community/Inkling-2-Mini-4bit \
  --suite all \
  --thinking off \
  --output-dir experiments/midsize-eval-202612/results/stage1-yutu
```

### Run Stage 2 on `spark` (includes `1K C8` and 3 repetitions)
```bash
python3 experiments/midsize-eval-202612/eval_runner.py \
  --model-id inkling-2-mini \
  --track stage2-spark \
  --base-url http://127.0.0.1:30000 \
  --served-model thinkingmachines/Inkling-2-Mini \
  --suite all \
  --thinking off \
  --repetitions 3 \
  --output-dir experiments/midsize-eval-202612/results/stage2-spark
```

### Generate comparison table
```bash
python3 experiments/midsize-eval-202612/summarize_results.py \
  --results-dir experiments/midsize-eval-202612/results/stage1-yutu \
  --baseline qwen38-27b \
  --markdown-out experiments/midsize-eval-202612/results/stage1-yutu/summary.md
```

## 4. Files
- [CONCLUSION.md](CONCLUSION.md) — Cross-platform evaluation conclusion (`yutu`, RunPod RTX PRO 6000 Blackwell, and DGX Spark GB10).
- [models.json](models.json) — Candidate registry (verified HF & MLX repo IDs, metadata, thinking flags).
- [cases.json](cases.json) — Standardized 12-case quality & functional evaluation suite.
- [eval_runner.py](eval_runner.py) — Zero-dependency OpenAI-compatible quality + serving-matrix runner.
- [summarize_results.py](summarize_results.py) — Aggregates per-model JSON results into a Markdown comparison table.
- [serve_stage2.sh](serve_stage2.sh) — Reusable vLLM Stage 2 Docker launcher.

The [Spark long-context agent replay](results/stage2-spark-agent/summary.md) compares exact tool arguments, prefix reuse and follow-up latency at 32K and 128K.
