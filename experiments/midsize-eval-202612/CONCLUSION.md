# 20B–35B Open-Weight Model Evaluation Conclusion (2026-12-02)

Cross-platform systematic evaluation of 20B–35B dense and lightweight-MoE open-weight models against our production `Qwen3.8-27B` baseline across three hardware tiers:

- **Stage 1 (`yutu`)**: Apple M3 Max, 64 GB unified memory, `mlx-lm` PR #2086 (`4-bit`), 1 rep.
- **Stage 2A (RunPod)**: NVIDIA RTX PRO 6000 Blackwell Server Edition (`sm_120`, 96 GB VRAM), `vLLM 0.34.1rc1.dev353`, 3 reps median.
- **Stage 2B (`spark`)**: NVIDIA DGX Spark GB10 (`sm_121`, 128 GB unified memory, 273 GB/s), `vllm/vllm-openai:nightly` vs production `qwen38-vllm-native-lora` (`v0.29.0`), 3 reps median.

All runs used identical client prompts ([cases.json](cases.json) + [eval_runner.py](eval_runner.py)), `thinking off`, `temperature=0`, unique per-request prefixes under concurrency (`1K C4` / `1K C8`), and `max_tokens=256` continuous generation (`failures=0`, `length_mismatches=0` across all reported serving rows).

Raw per-platform tables:
- [Stage 1 `yutu` summary](results/stage1-yutu/summary.md)
- [Stage 2A RunPod RTX PRO 6000 summary](results/stage2-runpod-pro6000/summary.md)
- [Stage 2B DGX Spark GB10 summary](results/stage2-spark/summary.md)

---

## 1. Executive Summary

| Model | Arch / Quant (Stage 2) | Gate Pass (`yutu` / `PRO6000` / `spark`) | `spark` 1K C1 Decode | `spark` 1K C8 Agg | `spark` 16K TTFT / Decode | Verdict |
|---|---|---|---:|---:|---|---|
| **`qwen38-27b`** (Baseline) | Dense 27B / NVFP4 | 11/12 · 11/12 · 11/12 | 30.3 tok/s | 109.9 tok/s | 11.96 s / 33.4 tok/s | Reliable dense baseline; strong Chinese + coding + native LoRA stack. |
| **`nemotron-35-lightning-30b`** | Hybrid Mamba-MoE 30B-A3B / NVFP4 | 11/12 · 10/12 · 10/12 | **80.0 tok/s** (+164%) | **233.0 tok/s** (+112%) | **2.64 s / 78.5 tok/s** | **Throughput winner**; 2.1×–2.6× faster than Qwen3.8 on `spark` with zero 16K decode drop. |
| **`nemotron-35-lightning-30b-dspark`** | Above + DSpark K7 (967M drafter) | — · — · 9/12* | **115.5 tok/s** (+281%) | **286.0 tok/s** (+160%) | **2.65 s / 111.1 tok/s** | **Best latency & throughput on `spark`**: DSpark adds +44% C1 / +42% 16K / +23% C8 speed. |
| **`gemma-4-26b-a4b`** | MoE 26B-A4B (MM) / BF16 | **12/12 · 12/12 · 12/12** | 23.9 tok/s (−21%) | 98.0 tok/s (−11%) | 5.28 s / 23.1 tok/s | Passed all 12 text/tool cases on all three platforms. |
| **`gemma-4-26b-a4b-nvfp4`** | MoE 26B-A4B / NVIDIA experts-only NVFP4 | — · — · 12/12 | 30.03 tok/s | 175.0 tok/s | 2.90 s / 29.25 tok/s | Faster long-input prefill and concurrent serving. Single-request decode fell 0.27 tok/s below the 30.3 target. |
| **`inkling-2-mini`** | Looped MoE 26.4B-A4.4B (MM) / NVFP4+MXFP8 | 7/12* · 6/12* · — | *(158.9 on PRO6000)* | *(631.1 on PRO6000)* | *(0.70 s / 151.2 on PRO6000)* | Fast looped-MoE with native tool calling in vLLM, **blocked for `thinking=off` short-reply workloads** due to `thinking_leak`. |

*\*Notes: `nemotron-35-lightning-30b-dspark` missed `chinese_constraint_dialogue` by 6 chars (96 vs 90 max); `inkling-2-mini` functional failures were caused by thinking-control/parser behavior rather than raw capability (see §3).*

---

## 2. Cross-Platform Performance Scaling

### 1K C1 Decode (tok/s) & 16K C1 Decode (tok/s)

| Model | `yutu` M3 Max (4-bit MLX) | `spark` GB10 (`vLLM`) | RunPod RTX PRO 6000 (`vLLM`) |
|---|---:|---:|---:|
| `qwen38-27b` | 16.5 / 7.6 | 30.3 / 33.4 | 65.9 / 65.0 |
| `gemma-4-26b-a4b` | 69.3 / 64.3 | 23.9 / 23.1 *(BF16)* | 137.1 / 132.5 *(BF16)* |
| `inkling-2-mini` | 32.2 / 30.8 | — | 158.9 / 151.2 |
| `nemotron-35-lightning-30b` | 109.8 / 100.5 | 80.0 / 78.5 | 345.9 / 342.9 |
| `nemotron-35-lightning-30b-dspark` | — | **115.5 / 111.1** | — |

---

## 3. Key Engineering Findings

### 1. `Nemotron-3.5-Lightning-30B-A3B-NVFP4` (+ DSpark K7) Dominates `spark` Throughput
- **Zero GB10 (`sm_121`) numeric divergence**: Functional Gate pass/fail outcomes matched RunPod RTX PRO 6000 (`sm_120`) on every single case (10/12).
- **DSpark K7 works out of the box in `vllm/vllm-openai:nightly`** via:
  ```text
  --speculative-config '{"method":"dspark","model":"nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark","num_speculative_tokens":7}'
  ```
  It lifted `spark` decode from **80.0 → 115.5 tok/s (+44%)** at 1K and **78.5 → 111.1 tok/s (+42%)** at 16K, and still delivered **+18% / +23%** gains at C4 / C8 concurrency (203.5 / 286.0 tok/s) at only ~25 ms extra TTFT.
- **Caveat**: Both NVFP4 runs missed `coding_lru_bugfix` (whereas 4-bit MLX passed it on `yutu`, 11/12). Before promoting to coding-heavy production traffic, run a targeted `evalplus` / real-traffic regression check. Also note `vllm 0.34.1rc1` no longer accepts `--mamba-cache-mode align` (omit it; default works cleanly).

### 2. Gemma 4 26B-A4B retained 12/12 with NVFP4 on Spark
- The **only model to score 12/12 (100%) across all three platforms** (`yutu` 4-bit MLX, RunPod BF16, `spark` BF16), with `thinking_leak=0`, Apache-2.0 license, and native multimodal input.
- On `yutu` (4-bit MLX, 400 GB/s unified memory), it hit **69.3 tok/s** (4.2× `qwen38-27b`). On `spark` (273 GB/s unified memory), running **unquantized BF16** dropped decode to **23.9 tok/s** (slower than NVFP4 `qwen38-27b`), even though 16K TTFT was 56% faster (5.28 s vs 11.96 s).
- On GB10, NVIDIA's experts-only NVFP4 checkpoint raised 1K single-request decode from 23.94 to 30.03 tok/s (+25%) and C8 aggregate throughput from 98.0 to 175.0 tok/s (+79%). The long-input profile returned its first token in 2.902 s, down from 5.279 s (−45%). Gemma tokenized this profile to 18,354 input tokens on NVFP4 and 18,350 on BF16.
- All 12 functional cases passed once. All 45 performance requests across three repetitions completed with 256 output tokens and no detected thinking leakage. The three 1K cold decode measurements were 30.06, 30.03 and 29.99 tok/s. The historical Qwen measurements spanned 26.84–42.11 tok/s, so the 0.27 tok/s shortfall against the preset 30.3 target does not establish a repeatable ranking.
- The run used checkpoint revision `a19cfe00be84568a6867111c9a68c9c44fdcffe6`, vLLM `0.34.1rc1.dev353+g94e09ea83` (image ID `f9fa1bfd9565`), a 65,536-token context limit, GPU memory utilization 0.75, prefix caching and Gemma 4 reasoning/tool parsers. [NVIDIA checkpoint](https://huggingface.co/nvidia/Gemma-4-26B-A4B-NVFP4/tree/a19cfe00be84568a6867111c9a68c9c44fdcffe6)

### 3. `Inkling-2-Mini` Has Strong Looped-MoE Speed, But `thinking=off` Is Not Production-Ready Yet
- On RTX PRO 6000 Blackwell (`vLLM 0.34.1rc1` with `--reasoning-parser inkling --tool-call-parser inkling`), it achieved **158.9 tok/s C1**, **631.1 tok/s C8**, **0.698 s 16K TTFT**, and **2/2 tool_calling + 2/2 reasoning**.
- However:
  1. On `yutu` (`mlx-lm` PR #2086), `mlx_lm.server` lacks a parser for `<|message_model|><|content_thinking|>` and `<|content_invoke_tool_json|>`, leaking raw control tokens into `content`.
  2. On `vLLM 0.34.1rc1`, passing `reasoning_effort: "none"` (both top-level and inside `chat_template_kwargs`) still leaked reasoning traces (`thinking_leak=57`), exhausting `max_tokens` (64–256) on short Chinese/long-context tasks before emitting `content`.
- **Actionable takeaway**: Revisit `Inkling-2-Mini` once upstream `vLLM` / `SGLang` properly honors `reasoning_effort: "none"` (or evaluate it specifically on `thinking=on` agentic coding workloads with larger token budgets).

### 4. Operational Lessons Captured
- **RunPod container disk**: `vllm/vllm-openai:nightly` leaves minimal free space on a 40 GB overlay root; always redirect `TMPDIR`, `VLLM_CACHE_ROOT`, `TRITON_CACHE_DIR`, and `FLASHINFER_WORKSPACE_BASE` onto `/workspace`.
- **`spark` maintenance windows**: Pre-pulling the ARM64 image and weights while production stays online, then using a `trap restore EXIT` script kept each real-hardware validation window to **~9–16 minutes** with automatic health-checked restoration of `qwen38-vllm-native-lora` and `gemma4-vllm-native-lora`.

---

## 4. Recommended Next Steps

1. **High-throughput / low-latency text & tool-use track on `spark`**: Run a sanitized production traffic replay (`goobot` / coding prompts) on **`Nemotron-3.5-Lightning-30B-A3B-NVFP4` (+ DSpark K7)** to verify real-world quality before considering it alongside or replacing `Qwen3.8-27B`.
2. **Gemma on Spark** met the 12/12 quality and ≤5.3 s long-input TTFT criteria. The single-request decode median fell below the ≥30.3 tok/s criterion, so the conditional Chinese tool-workflow and image evaluations were skipped. Concurrent serving and long-input prefill are its strongest measured use cases.
3. **Keep `Qwen3.8-27B` as production anchor** for any workload requiring existing native per-request LoRA adapters (`qwen3.8-27b-uncensored` / `qwen3.8-27b-cute`).

### Mac mini M4 follow-up

On the 16 GiB Mac mini, the UD-IQ3_S GGUF passed all 11 functional cases that fit the 2K context window. Single-request decode reached 27.80 tok/s, while host swap rose from zero to 4.58 GiB. This configuration suits occasional short text requests. [Mac mini measurements](results/stage1-mac-mini-m4/summary.md)

The smaller UD-IQ2_M checkpoint also passed 11/11 and improved median decode to 31.32 tok/s (+13%). First-token latency was similar at 3.44 s. Host swap rose by 1.84 GiB from its own starting level, peaking at 3.58 GiB. Both quantizations reached warning memory pressure. Prefer IQ2_M for the tested short, single-user workload.

The 8.67 GB IQ1_M checkpoint reached 34.82 tok/s with a smaller observed swap increase (+0.61 GiB) but passed only 5/11, including 0/3 coding and 0/2 reasoning. Memory pressure still reached warning. Keep IQ2_M for short interactive use. [IQ1_M results](results/stage1-mac-mini-m4/summary.md#iq1_m-comparison)
