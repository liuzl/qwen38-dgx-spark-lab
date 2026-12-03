# Chinese tool-call prefix replay on DGX Spark

## Results on December 3, 2026

Qwen3.6 and Gemma both completed every tool chain. Qwen3.6 produced the earliest cold response at both lengths. Gemma completed the follow-up slightly sooner at 32K and in the single long pilot. For the next production-quality replay, take both forward and include multi-turn recovery, actual tool schemas and concurrent sessions. One synthetic ticket task cannot establish a general quality ranking.

| Model | Input | End-to-end pass | Cold / follow-up prompt tokens | Cold / follow-up TTFT (s) | Follow-up cached / uncached tokens | Cold / follow-up duration (s) | Cold / follow-up sampled KV (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| qwen38 | 32K | 3/3 | 31,235 / 32,331 | 25.23 / 3.54 | 28,016 / 4,315 | 25.85 / 4.40 | 3.97 / 4.03 |
| qwen36 | 32K | 3/3 | 31,235 / 32,380 | 4.39 / 0.60 | 29,568 / 2,812 | 5.53 / 1.77 | 0.54 / 0.38 |
| gemma26 | 32K | 3/3 | 31,029 / 32,096 | 5.36 / 0.72 | 30,976 / 1,120 | 5.89 / 1.66 | 1.89 / 0.41 |
| muse | 32K | 0/3 | 31,204 / 32,304 | 26.86 / 1.36 | 31,168 / 1,136 | 48.52 / 13.57 | 1.02 / 0.48 |
| muse-low | 32K | 1/1 | 31,201 / 32,298 | 26.78 / 1.40 | 31,168 / 1,130 | 36.07 / 9.32 | 1.02 / 0.52 |
| qwen38 | 128K | 1/1 | 128,796 / 129,893 | 152.25 / 4.78 | 126,896 / 2,997 | 152.93 / 5.78 | 6.98 / 5.53 |
| qwen36 | 128K | 1/1 | 128,796 / 129,893 | 36.38 / 1.83 | 126,720 / 3,173 | 36.85 / 2.65 | 1.41 / 1.31 |
| gemma26 | 128K | 1/1 | 128,585 / 129,654 | 46.00 / 1.30 | 128,512 / 1,142 | 46.59 / 2.39 | 2.83 / 1.34 |
| muse | 128K | 0/1 | 128,348 / 129,449 | 127.44 / 1.82 | 128,320 / 1,129 | 150.49 / 13.89 | 2.21 / 1.69 |

Values are per-column medians at 32K and individual observations at 128K. Duration runs from sending the request to end of stream, a closer proxy for when the caller can consume complete tool arguments than the first delta. All cold requests reported zero cached tokens. All four engines reused a substantial prefix. The utilization figures estimate sampled occupied pool bytes and can include unrelated production activity; they do not represent per-session allocations or an architectural bytes/token measurement.

At the common 256-token budget, Muse exhausted the cold generation allowance on reasoning in all four standard trials. The second call succeeded after the evaluator supplied a reference lookup, so those trials receive zero end-to-end credit. A 32K pilot using the template's native low reasoning strength completed both calls. More independent low-strength trials would be needed for a reliable latency or quality comparison.

## Workload

Each trial begins with a unique system nonce and an archive whose middle record supplies a ticket ID. With automatic tool selection, the model must first call `lookup_ticket(ticket)`. The evaluator appends the assistant call and a synthetic tool response containing roughly 1,024 tokens and a new queue ID. Without another user prompt, the model must call `submit_route(ticket, queue)`. Success requires both function names and both argument objects to match. When the lookup fails, the evaluator injects the expected lookup so the follow-up can still be diagnosed, and scores the full workflow as failed. The fixture runs entirely on loopback and neither tool modifies an external system.

Three independent cold/follow-up pairs target 30,720 history tokens. A one-pair long pilot targets 128,000 history tokens for models with observed cache reuse. The script calibrates the filler against each model's tokenizer. Token counts include the serialized chat template and tool definitions. Runs use greedy sampling, auto tool choice, a 256-token output budget per call, and a request to disable thinking. The served template determines how that request is interpreted. The reported TTFT is the first streamed content, reasoning or tool delta. Cache misses are follow-up prompt tokens minus reported cached tokens. The process-wide KV utilization gauge is sampled every 0.5 s and multiplied by the configured pool size when available. The estimate covers occupancy seen by the engine, subject to its metrics refresh interval and any concurrent traffic.

## Reproduction

Use a fresh seed for a new cold run. For an isolated cross-model comparison, reuse the same seed on each fresh model engine. The endpoint must expose vLLM's tokenization, streaming chat and metrics APIs.

```sh
python3 experiments/midsize-eval-202612/agent_prefix_replay.py \
  --base-url http://127.0.0.1:30000 --model qwen36 \
  --seed round2-32k --pool-bytes 17179869184 --output /tmp/qwen36-32k.json
```

The 128K pilot adds `--history-tokens 128000 --repetitions 1` and uses a distinct seed and output path.

## Checkpoints

| Serving label | Weight revision | Runtime |
|---|---|---|
| qwen38 | Existing Qwen3.8-27B production container | vLLM 0.29.0, MTP-7, FP8 KV |
| qwen36 | [NVIDIA Qwen3.6-35B-A3B NVFP4](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4/tree/1355db6a052410cfd62085d94b58866fd0f2c3c5) | Spark arm64 nightly, Qwen3 reasoning and Qwen3 XML tool parsers |
| muse | [NVIDIA Muse Glimmer 30B NVFP4](https://huggingface.co/nvidia/Muse-Glimmer-30B-NVFP4/tree/47818374517751c48c55cde2621594926b1888b6) | Same nightly, Muse Glimmer reasoning and tool parsers |
| gemma26 | [NVIDIA Gemma 4 26B-A4B NVFP4](https://huggingface.co/nvidia/Gemma-4-26B-A4B-NVFP4/tree/a19cfe00be84568a6867111c9a68c9c44fdcffe6) | Same nightly, Gemma 4 reasoning and tool parsers |

The three isolated engines used vLLM image ID `f9fa1bfd9565` (registry digest `sha256:3f80650e404965216b36042caca709598d4163342366d86c4247a06541eca81d`), TP=1, 131,072 positions, a 16 GiB KV pool, up to four sequences, 8,192 batched tokens, chunked prefill, prefix caching and prompt token details. Qwen3.6 used FlashInfer attention, Marlin MoE and FP8 KV. Gemma and Muse used automatic KV dtype selection. These engines had no speculative draft model. Qwen3.8 ran with its existing production image and MTP configuration. Absolute times compare the deployed paths, including their engines and cache formats.

The batch nonce, ticket ID and queue ID use separately labelled SHA-256 inputs. An earlier diagnostic derived both IDs from the batch nonce; its Qwen measurements were discarded. Muse's bundled template defaults to high reasoning strength and does not consult the shared `enable_thinking` flag. A separate single-pair diagnostic uses `--reasoning-strength low` and its own seed. That diagnostic tests feasibility with a different setting and input.
