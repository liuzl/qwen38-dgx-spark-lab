# Open-weight models to watch for long-context agents

**Snapshot: December 3, 2026.** The priorities below reflect three decisions for this lab: what to benchmark on DGX Spark, what attention and state-management features to study for accelerator support, and which models to use as quality references. Inclusion requires weight files under the publisher's model account. Licenses vary by checkpoint. Context limits and architectural specifications below come from publisher material. Performance figures identified as lab results come from our own evaluations. No additional inference runs were performed for this survey.

## Next benchmarks and existing controls

| Checkpoint | Why track it | Decision or test | Source |
|---|---|---|---|
| Qwen3.6-35B-A3B | Apache 2.0, 35B total / 3B active, hybrid linear and full attention, 262,144 native context | First new candidate. Pair with Qwen3.8-27B on Chinese tool use and warm-prefix latency. Similar total weight scale, different active compute. | [Qwen](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) |
| Meta Muse Glimmer 30B | Apache 2.0, 131,072+ advertised context and an official GGUF distribution | Second new candidate. Adds an independent model family in the same size class. Check tool arguments, memory use and cached follow-ups. | [Meta](https://huggingface.co/meta-models/Muse-Glimmer-30B) · [Official GGUF](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF) |
| Qwen3.8-27B | Apache 2.0 dense multimodal checkpoint with hybrid attention and an established local serving path | Production control for quality, latency and adapter-dependent workloads. | [Qwen](https://huggingface.co/Qwen/Qwen3.8-27B) |
| Gemma 4 26B-A4B-it | Apache 2.0, sparse MoE with global and sliding-window attention | Quality and portability control. On Spark, NVFP4 passed 12/12 and delivered 30.03 tok/s single-request decode. | [Google](https://huggingface.co/google/gemma-4-26B-A4B-it) · [Lab results](../experiments/midsize-eval-202612/CONCLUSION.md) |
| Nemotron 3.5 Lightning 30B-A3B | Mamba-2, MoE and attention in one model, with a released DSpark drafter | Throughput control. On Spark, single-request decode rose from 80.0 to 115.5 tok/s with DSpark, while the functional score fell from 10/12 to 9/12. Replay real tool workflows before promoting it. | [NVIDIA](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4) · [Lab results](../experiments/midsize-eval-202612/results/stage2-spark/summary.md) |

## Architecture and capacity references

| Checkpoint | What changes the engineering decision | Source |
|---|---|---|
| DeepSeek-V4.1-Flash-1017 | First priority for cache design. The original V4.1-Flash card reports 890 B/token for global history with CSA2, cross-layer reuse and FP4 main KV. The October checkpoint updates agent and coding behavior. Account separately for local state and full weight residency. | [October weights](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) · [Architecture and byte count](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) |
| Qwen3.8-Flash-Next | 125B backbone / 6B active, plus 51B n-gram embeddings and 4B MTP. Tests whether the runtime can place lookup tables and recurrent state efficiently. The open checkpoint has 262,144 native context; hosted defaults differ. Qwen Community License 1.0. | [Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) |
| Tencent Hy4-flash | About 220B including 64B Engram, about 12B active, 1M advertised context and an integrated DFly2 drafter. A second placement and bandwidth case for large lookup tables. Tencent Hy License. | [Tencent](https://huggingface.co/tencent/Hy4-flash) |
| inclusionAI Ling-3.2-air | MIT, 124B / 5.5B active, hybrid-linear MoE aimed at workflow automation and document reasoning. Useful intermediate scale for a board-level feasibility study. The publisher's 256K serving example uses four datacenter GPUs. | [inclusionAI](https://huggingface.co/inclusionAI/Ling-3.2-air) |
| Inkling 2 Mini | Apache 2.0, looped MoE, 26.4B weights, 3.4B active parameters and 5.4B effective active compute with three passes. Retest when thinking-mode control improves; our previous runs hit response limits on short tasks. | [Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [Lab results](../experiments/midsize-eval-202612/CONCLUSION.md) |

## Frontier references for application quality

| Checkpoint | Use in the evaluation | Source |
|---|---|---|
| Kimi K3.1 Pro | First choice for a large quality reference on long-running multimodal agent tasks. 2.8T total / 104B active, 1M context, model-specific license. Compare task completion on the same prompts and tool schema. | [Moonshot](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) |
| GLM-5.3 | Long-horizon software engineering reference. Its card documents agent harnesses, context management and generation budgets; record those settings when interpreting published scores. Model-specific license. | [Z.ai](https://huggingface.co/zai-org/GLM-5.3) |
| MiniMax-M3.1-Flash | Multimodal document and computer-use reference. 428B total / 23B active, up to 1M context, MiniMax Community License. | [MiniMax](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) |
| Mistral Large 4 | Large multilingual multimodal MoE and quantization reference, about 1T total / 52B active including embeddings and output layers. An official NVFP4 checkpoint gives a second weight format to inspect. | [Mistral](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B) |

## What would change the shortlist

For the next Spark comparison, use Qwen3.6-35B-A3B and Muse Glimmer against the existing Qwen and Gemma controls. Begin with the same 32K input budget and Chinese tool schema. Measure task completion, correct tool arguments, cold time to first token, time to first token after appending a 1K tool result to a reused 30K prefix, and occupied cache bytes. Repeat at 128K only after verifying both backends actually retain and reuse the prefix. The first [DGX Spark tool-call replay](../experiments/midsize-eval-202612/results/stage2-spark-agent/summary.md) records the measured results.

For accelerator planning, evaluate DeepSeek's compressed history, Qwen's hybrid recurrent state and Tencent's Engram placement separately. A large nominal context or low active parameter count does not establish that a checkpoint fits a board or that its operators are supported. Existing byte estimates and the distinction between global cache and total session state are documented in the [KV cache reference](kv-cache-by-architecture.md).
