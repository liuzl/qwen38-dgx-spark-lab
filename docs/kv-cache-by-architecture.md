# 常见开放权重模型的 KV cache：每个 token 占多少字节？

2026-12-03。面向长上下文 agent 和推理硬件容量规划。以下数字按**一份模型、一条文本序列、跨全部层与设备合计**。除注明厂商披露的行外，均为配置推算的张量载荷，未经各后端实测。

以 128K（131,072 token）的单条历史为例，Llama 3.1 8B 的 BF16 KV 是 **16 GiB**，Gemma 4 26B-A4B 在滑窗正确回收时约 **2.70 GiB**。DeepSeek-V4.1-Flash 的官方值 **890 B/token** 对应约 **111.25 MiB 全局历史缓存**，运行时还要另计局部状态。这三项差异来自注意力结构、缓存精度和统计范围；总参数量或每步激活的专家数不足以推导 KV 大小。

## 1. 统一计算口径

对常规注意力，设某层有 H 个 **KV 头**，K、V 的头维度分别为 Dk、Dv，每元素字节数为 bk、bv。这一层每留存一个位置需 `H × (Dk × bk + Dv × bv)` 字节。常见的 K/V 等宽、均为 BF16 时可简化为 `4 × H × D`。逐层相加得到整模型的 B/token。MHA 有与查询头等量的 KV 头，GQA 由一组查询头共享一个 KV 头，MQA 整组共享一个。MoE 改变前馈层的计算与权重，公式只使用注意力配置。

有滑窗时，对每个全局层乘历史长度 T，对窗口 W 的局部层乘 `min(T,W)`。本文表里的“新增 B/token”指**窗口填满后**再追加一个位置的增长量；短提示阶段局部层也会增长。表中 1 KiB = 1,024 B，1 GiB = 2³⁰ B。序列长度包括提示、工具结果和已经生成的 token。

## 2. 标准精度对照：BF16 或 FP16，每元素 2 B

| 架构与代表模型 | 决定增长量的配置 | 新增 B/token | 单会话容量示例 | 来源 |
|---|---|---:|---|---|
| MHA · GPT-2 small | 12 层 × 12 KV 头 × 64 维 | 36,864 | 原生 1K 时 36 MiB | [模型配置](https://huggingface.co/openai-community/gpt2/blob/main/config.json) |
| MQA · Falcon-7B | 32 层 × 1 KV 头 × 64 维 | 8,192 | 2K 时 16 MiB | [模型配置](https://huggingface.co/tiiuae/falcon-7b/blob/main/config.json) |
| GQA · Llama 3.1 8B | 32 × 8 × 128 | 131,072 | 128K 时 16 GiB | [Meta 模型卡](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) · [技术报告](https://arxiv.org/abs/2407.21783) |
| GQA · Llama 3.3 70B | 80 × 8 × 128 | 327,680 | 128K 时 40 GiB | [Meta 配置](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct/blob/main/config.json) |
| GQA · Qwen2.5-7B-Instruct | 28 × 4 × 128，默认配置关闭滑窗 | 57,344 | 默认 32K 时 1.75 GiB | [模型配置](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json) |
| GQA + MoE · Qwen3-30B-A3B | 48 × 4 × 128 | 98,304 | 32K 时 3 GiB | [模型配置](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json) |
| 全滑窗 GQA · Mistral-7B-v0.1 | 32 × 8 × 128，窗口 4,096 | 0 | 填窗前 131,072 B/token；滚动缓存上限 512 MiB | [模型配置](https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/main/config.json) |
| 全局与滑窗交替 · gpt-oss-20b | 12 个全局层、12 个窗口 128 的局部层，均为 8 头 × 64 维 | 24,576 | 128K 时 3 GiB + 3 MiB | [模型配置](https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json) |
| 全局与滑窗混合 · Gemma 4 26B-A4B | 5 个全局层 × 2 头 × 512 维；25 个局部层 × 8 头 × 256 维，窗口 1,024 | 20,480 | 128K 时 2.50 GiB + 200 MiB ≈ 2.70 GiB | [模型配置](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/main/config.json) |
| 全注意力 + 线性注意力 · Qwen3.5-35B-A3B | 10 个全局层 × 2 头 × 256 维；30 个线性层另存递归状态 | 20,480 | 128K 时 2.50 GiB + 线性层状态 | [模型配置](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json) |
| 全注意力 + 线性注意力 · Qwen3.8-27B | 16 个全局层 × 4 头 × 256 维；48 个线性层另存递归状态 | 65,536 | 128K 时 8 GiB + 线性层状态 | [模型配置](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json) |
| MLA · DeepSeek-V3 / 完整版 R1 | 61 层，每层缓存 512 维压缩潜向量 + 64 维位置键 | 70,272 | 128K 时约 8.58 GiB | [V3 配置](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json) · [R1 配置](https://huggingface.co/deepseek-ai/DeepSeek-R1/blob/main/config.json) · [两种注意力实现](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py) |

**两个容易算错的地方。** Gemma 行按 K/V 分别落盘到缓存估算，且假设后端回收滑窗；若全部层都为 128K 分配完整 BF16 KV，该配置会升至 **27.5 GiB**。Qwen 两个混合架构的线性层在自回归解码时保留递归矩阵和短卷积历史；表中把它们计作与 T 无关的附加项。支持前缀或分支恢复的服务端可能额外保存中间快照。DeepSeek-R1 的 Qwen/Llama 蒸馏版应按各自骨干重算，MLA 一行适用于完整模型在压缩缓存路径下的表现。[Gemma 配置](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/main/config.json) · [Qwen3.5 实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py) · [R1 模型列表](https://huggingface.co/deepseek-ai/DeepSeek-R1)

## 3. DeepSeek 官方公布的全局历史缓存

以下采用 DeepSeek-V4.1-Flash 模型卡图 1 的原始字节数，保留各代自身的缓存格式。128K 一栏把每 token 字节数乘以 131,072，用于比较全局历史载荷；它不代表每个版本都支持该长度，也不代表整台设备的内存占用。[官方模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [原始对比图](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/assets/dsv41_kv_cache.png)

| 模型 | 厂商披露的全局 B/token | 128K 等量历史对应的载荷 |
|---|---:|---:|
| DeepSeek-V1 | 389,120 | 47.50 GiB |
| DeepSeek-V3.2 | 48,068 | 5.87 GiB |
| DeepSeek-V4-Flash | 3,514 | 439.25 MiB |
| DeepSeek-V4.1-Flash | **890** | **111.25 MiB** |

V4.1-Flash 的因果编码器–解码器结构、CSA2 跨层缓存与索引复用，以及 FP4 主 KV 共同降低全局缓存。局部滑窗、运行时临时缓冲和分配器开销仍需按后端另计。官方所说的 SSD 持久化缓存降至上一代约 1/8，还利用了恢复时重算局部滑窗的机制；这个比例不能直接乘到在线内存预算。V3.2 一行同样沿用厂商统计口径，不宜用它反推前表 V3/R1 的 BF16 潜向量维度。[DeepSeek 官方说明](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)

## 4. 给长上下文 agent 做容量规划

1. **先看自己的模型与后端。** 核对缓存 dtype、KV 头数、层类型、滑窗回收和 MLA 压缩路径。权重是 INT4 或 GGUF IQ2_M，无法单独确定 KV 精度。以 Gemma 为例，128K 时全 16-bit KV 约 2.70 GiB；理想全 8-bit 约 1.35 GiB；只把全局层改为 8-bit 则约 1.45 GiB。量化比例未含 scale、补齐与临时解量化缓冲。
2. **独立会话按实际驻留长度求和。** 四条独立的满 128K Gemma 会话约占 10.78 GiB 的 16-bit KV。相同前缀只有在后端复用实际物理页时才能扣除一次；工具返回后的新后缀仍需要自己的位置。流水线分片按该芯承载的层数计算，张量并行还要检查 KV 头是否复制。总量除以芯片数可能低估最满的一颗。
3. **实测两个量。** 在相同引擎、dtype、并发下，记录 8K、32K、128K 的已用 KV 页、每页字节数和每芯峰值。在滑窗填满后用两点差值估算每新增 token 的边际开销。对于启动即预留整池的引擎，应读已用页统计；进程显存可能始终不变。再用相同 30K 前缀追加 1K 工具结果，记录命中 token、实际重算 token 和首 token 延迟，验证前缀在真实 agent 循环中能否复用。

本文的容量预算不含权重、prefill 工作区、通信缓冲或并发调度开销。尤其是 128K 下的首 token 延迟与检索正确性，需要分别实测。
