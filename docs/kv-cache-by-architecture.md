# KV cache bytes per token across open-weight architectures

December 3, 2026. Figures cover one text sequence on one model replica, summed across all layers and devices. Unless attributed to the model publisher, they are tensor payload estimates derived from model configurations. Actual allocations depend on the inference backend.

For a 128K-token history (131,072 tokens), Llama 3.1 8B needs **16 GiB** of BF16 KV. Gemma 4 26B-A4B needs about **2.70 GiB** when the backend recycles its local windows. DeepSeek reports **890 B/token** for V4.1-Flash, or **111.25 MiB of global history** at 128K, plus local state. These figures depend on attention layout, cache precision and which tensors are counted. Parameter count and active expert count alone do not determine cache size.

## How to calculate cache growth

For a conventional attention layer with H key/value heads, key and value dimensions Dk and Dv, and element widths bk and bv in bytes, one retained position occupies `H × (Dk × bk + Dv × bv)` bytes. With equal dimensions D and BF16 keys and values, this becomes `4 × H × D`. Sum over layers to get bytes per token. Multi-head attention (MHA) has one KV head per query head. Grouped-query attention (GQA) shares a KV head within each query group. Multi-query attention (MQA) shares one across all query heads. Mixture-of-experts (MoE) routing affects feed-forward weights and compute. Only the attention configuration enters this formula.

For a history of T tokens, multiply each global layer’s payload by T and each local layer’s payload by `min(T,W)`, where W is its window size. **Incremental B/token** below measures growth after the local windows fill. Local layers also grow during the initial prompt. History includes prompt tokens, tool results and generated tokens. Units are binary: 1 KiB = 1,024 B and 1 GiB = 2³⁰ B.

## BF16 and FP16 reference estimates (2 bytes per element)

| Architecture and model | Layers × KV heads × head dimension | Incremental B/token | Cache for one sequence | Source |
|---|---|---:|---|---|
| MHA · GPT-2 small | 12 × 12 × 64 | 36,864 | 36 MiB at its native 1K limit | [Config](https://huggingface.co/openai-community/gpt2/blob/main/config.json) |
| MQA · Falcon-7B | 32 × 1 × 64 | 8,192 | 16 MiB at 2K | [Config](https://huggingface.co/tiiuae/falcon-7b/blob/main/config.json) |
| GQA · Llama 3.1 8B | 32 × 8 × 128 | 131,072 | 16 GiB at 128K | [Meta model card](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) · [Technical report](https://arxiv.org/abs/2407.21783) |
| GQA · Llama 3.3 70B | 80 × 8 × 128 | 327,680 | 40 GiB at 128K | [Meta config](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct/blob/main/config.json) |
| GQA · Qwen2.5-7B-Instruct | 28 × 4 × 128, sliding window disabled by default | 57,344 | 1.75 GiB at the default 32K limit | [Config](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json) |
| GQA + MoE · Qwen3-30B-A3B | 48 × 4 × 128 | 98,304 | 3 GiB at 32K | [Config](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json) |
| Sliding-window GQA · Mistral-7B-v0.1 | 32 × 8 × 128, window 4,096 | 0 | Grows by 131,072 B/token until the rolling cache reaches 512 MiB | [Config](https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/main/config.json) |
| Alternating global and sliding-window attention · gpt-oss-20b | 12 global and 12 local layers, all 8 × 64, local window 128 | 24,576 | 3 GiB + 3 MiB at 128K | [Config](https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json) |
| Global and sliding-window attention · Gemma 4 26B-A4B | 5 global × 2 × 512 and 25 local × 8 × 256, local window 1,024 | 20,480 | 2.50 GiB + 200 MiB ≈ 2.70 GiB at 128K | [Config](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/main/config.json) |
| Full and linear attention · Qwen3.5-35B-A3B | 10 global × 2 × 256 and 30 linear layers with recurrent state | 20,480 | 2.50 GiB + linear-layer state at 128K | [Config](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json) |
| Full and linear attention · Qwen3.8-27B | 16 global × 4 × 256 and 48 linear layers with recurrent state | 65,536 | 8 GiB + linear-layer state at 128K | [Config](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json) |
| Multi-head latent attention (MLA) · DeepSeek-V3 / full R1 | 61 layers, each storing a 512-element compressed latent and a 64-element positional key | 70,272 | About 8.58 GiB at 128K | [V3 config](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json) · [R1 config](https://huggingface.co/deepseek-ai/DeepSeek-R1/blob/main/config.json) · [Attention implementations](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py) |

The Gemma estimate assumes separate K and V storage and a rolling local cache. Allocating full-length BF16 KV for every layer would raise its 128K footprint to **27.5 GiB**. The two hybrid Qwen models also retain recurrent matrices and a short convolution history during autoregressive decoding. Their size is independent of T, although backends may store intermediate snapshots to restore prefixes or branches. The MLA estimate applies to the full DeepSeek models using the compressed cache path. R1 distillations inherit the cache layout of their respective Qwen or Llama backbones. [Gemma config](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/main/config.json) · [Qwen3.5 implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py) · [R1 model list](https://huggingface.co/deepseek-ai/DeepSeek-R1)

## Qwen open-weight MoE models

The table compares the attention cache for specific MoE checkpoints. Routed experts are shown as top-k/total for each MoE block, excluding shared experts. For example, Qwen3-30B-A3B routes to 8 of 128 experts, but its BF16 KV growth comes from 48 full-attention layers with 4 KV heads of dimension 128: `48 × 4 × 128 × 4 bytes = 98,304 B/token`.

| Checkpoint | Routed experts | Full / linear layers | KV heads × head dim (full layers) | Additional B/token | 32K KV (GiB) | 128K KV (GiB) | Official checkpoint |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen1.5-MoE-A2.7B | 4/60 | 24 / 0 | 16 × 128 | 196,608 | — | — | [Config](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/blob/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9/config.json) |
| Qwen2-57B-A14B-Instruct | 8/64 | 28 / 0 | 4 × 128 | 57,344 | 1.75 | — | [Config](https://huggingface.co/Qwen/Qwen2-57B-A14B-Instruct/blob/50896d66b39f1425d63720541a66c7df13e053c0/config.json) |
| Qwen3-30B-A3B | 8/128 | 48 / 0 | 4 × 128 | 98,304 | 3 | — | [Config](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/config.json) |
| Qwen3-235B-A22B | 8/128 | 94 / 0 | 4 × 128 | 192,512 | 5.875 | — | [Config](https://huggingface.co/Qwen/Qwen3-235B-A22B/blob/8efa61729e24bd65b1d152b5ab5409052aa80e65/config.json) |
| Qwen3-Coder-480B-A35B-Instruct | 8/160 | 62 / 0 | 8 × 128 | 253,952 | 7.75 | 31 | [Config](https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct/blob/9d90cf8fca1bf7b7acca42d3fc9ae694a2194069/config.json) |
| Qwen3-Next-80B-A3B-Instruct | 10/512 | 12 / 36 | 2 × 256 | 24,576 | 0.75 | 3 | [Config](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/config.json) |
| Qwen3-Coder-Next | 10/512 | 12 / 36 | 2 × 256 | 24,576 | 0.75 | 3 | [Config](https://huggingface.co/Qwen/Qwen3-Coder-Next/blob/a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb/config.json) |
| Qwen3.5-35B-A3B | 8/256 | 10 / 30 | 2 × 256 | 20,480 | 0.625 | 2.5 | [Config](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json) |
| Qwen3.5-122B-A10B | 8/256 | 12 / 36 | 2 × 256 | 24,576 | 0.75 | 3 | [Config](https://huggingface.co/Qwen/Qwen3.5-122B-A10B/blob/dc4d348443bc740c68e2d77492492c11606384d5/config.json) |
| Qwen3.5-397B-A17B | 10/512 | 15 / 45 | 2 × 256 | 30,720 | 0.9375 | 3.75 | [Config](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/8472618112abcbd45acbcdc58436aff4233c23f7/config.json) |
| Qwen3.6-35B-A3B | 8/256 | 10 / 30 | 2 × 256 | 20,480 | 0.625 | 2.5 | [Config](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/config.json) |
| Qwen3.8-Flash-Next | 10/512 | 12 / 36 | 2 × 256 | 24,576 | 0.75 | 3 | [Config](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json) |
| Qwen3.8-2.4T-A95B | 10/512 | 23 / 69 | 4 × 256 | 94,208 | 2.875 | 11.5 | [Config](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/4f885e51d6bbfee5866446d56d3f96f336c39723/config.json) |

Both capacity columns count K and V at two bytes per element. For hybrid models, add the recurrent and convolution state of the linear layers to each session. A dash marks a length above the checkpoint’s configured position limit. For Qwen1.5-MoE-A2.7B, the native 8K window needs 1.50 GiB.

For a long-context agent, Qwen3.6-35B-A3B and Qwen3.8-Flash-Next add **20 KiB** and **24 KiB** per token, respectively, with additional per-session state. Qwen3.8-2.4T-A95B adds **92 KiB/token**, close to Qwen3-30B-A3B at **96 KiB/token**, despite the large difference in model weight size. This follows from their different full-attention layer counts and KV head layouts.

## DeepSeek’s published global history cache sizes

Figure 1 of the V4.1-Flash model card reports global bytes per token using each generation’s own cache format. The final column multiplies the published value by 131,072 to compare equal-length histories. Native context limits and total device allocations must be checked separately. [Model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [Original figure](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/assets/dsv41_kv_cache.png)

| Model | Reported global B/token | Payload for a 128K-equivalent history |
|---|---:|---:|
| DeepSeek-V1 | 389,120 | 47.50 GiB |
| DeepSeek-V3.2 | 48,068 | 5.87 GiB |
| DeepSeek-V4-Flash | 3,514 | 439.25 MiB |
| DeepSeek-V4.1-Flash | **890** | **111.25 MiB** |

V4.1-Flash combines a causal encoder–decoder, CSA2 cross-layer cache and index reuse, and an FP4 main KV cache. Local windows, temporary buffers and allocator overhead add to the global figure. DeepSeek’s separate SSD estimate of roughly 1/8 of the previous generation’s persistent cache also accounts for replaying a local window on restore. That ratio applies to persistent storage. The V3.2 figure likewise uses DeepSeek’s reporting convention. Use the V3/R1 configurations above for BF16 latent dimensions. [DeepSeek model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)

## Capacity planning for long-context agents

1. **Check what the backend stores.** Confirm cache dtype, KV heads, layer types, window recycling and MLA cache mode. An INT4 or GGUF IQ2_M weight file can be served with several KV precisions. At 128K, Gemma needs about 2.70 GiB with 16-bit KV, an ideal 1.35 GiB with 8-bit KV throughout, or 1.45 GiB with only global KV reduced to 8 bits. Quantization scales, padding and temporary dequantization buffers add to these estimates.
2. **Sum resident histories and check the busiest device.** Four independent 128K Gemma sessions use about 10.78 GiB of 16-bit KV. Count a common prefix once only when the backend shares its physical pages. Each tool-result suffix adds new positions. With pipeline parallelism, sum the layers assigned to each device. With tensor parallelism, check whether KV heads are replicated. An even division of the total can underestimate peak per-device occupancy.
3. **Measure growth and prefix reuse separately.** At fixed engine, dtype and concurrency, record used KV pages, bytes per page and peak per-device memory at 8K, 32K and 128K. Once local windows fill, divide the change in occupied bytes by the change in token count. For engines that reserve a pool at startup, process memory can stay flat while page occupancy grows. Then append a 1K tool result to the same 30K prefix and measure cache hits, recomputed tokens and time to first token.

Budget weights, prefill workspace, communication buffers and scheduling overhead separately. At the intended context length, test first-token latency and retrieval accuracy alongside memory use.
