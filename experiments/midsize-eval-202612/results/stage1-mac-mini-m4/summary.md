# Gemma 4 26B-A4B on a 16 GiB Mac mini M4

On 2026-12-02, the IQ3_S text model completed all 11 eligible functional cases and decoded at 27.80 tok/s on the single-request benchmark. System swap grew from zero to 4.58 GiB during this short run. Occasional interactive inference is feasible. Sustained service on this shared host would need a lower memory footprint.

## Test conditions

- Apple M4, 16 GiB unified memory, macOS 27.0.1. llama.cpp macOS arm64 build b12921 (`08dc1cea9`), automatic device fit, one slot, 2,048-token context, reasoning off, no vision projector.
- Unsloth UD-IQ3_S GGUF, 11,289,671,136 bytes, verified SHA-256 `878be93f9c238ea853b3fd1eb602637ce3cf1cddea56dc345d9a7bf2d6093e29`. [Checkpoint](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/tree/c099eb48e663fd284577b04978a94ffccb261841)
- The existing evaluator sent requests through an SSH tunnel to the loopback server. Each eligible functional case ran once. The 4K needle task exceeds the configured window and was skipped. Tool calling passed 2/2, coding 3/3, reasoning 2/2, Chinese 3/3 and state tracking 1/1. No thinking leakage was detected.

## Single-request performance

Each request used 1,245 input tokens and generated all 256 requested tokens. The same prompt was issued twice within each repetition. Cache reuse was 22 input tokens on the first request and 1,244 on the repeat.

| Request | Time to first token, three runs (s) | Median TTFT | Decode, three runs (tok/s) | Median decode |
|---|---|---:|---|---:|
| First | 3.411 / 3.401 / 3.445 | 3.411 s | 27.78 / 27.89 / 27.80 | 27.80 tok/s |
| Repeated | 0.108 / 0.151 / 0.096 | 0.108 s | 27.91 / 26.21 / 27.93 | 27.91 tok/s |

## Memory pressure

System-wide sampling approximately every three seconds showed normal pressure before loading and warning pressure during generation. Swap rose through the performance runs and peaked at 4,692 MiB. After the test server exited, memory pressure returned to normal and swap usage measured 2,458 MiB. These measurements include other processes on the host. The model file remains cached for reuse.

## IQ2_M comparison

On the same M4, Unsloth UD-IQ2_M passed all 11 eligible cases, including both tool calls and all three Chinese tasks, with no detected thinking leakage. The run used the same checkpoint revision, llama.cpp binary, 2,048-token window, single slot, evaluator and output budgets. The IQ2_M file was 10,014,755,296 bytes and matched SHA-256 `3fe245f4436ab44c103291222e81c514e53ca382871b555df24fea11e36b3c3a`.

| Measurement | IQ3_S | IQ2_M |
|---|---:|---:|
| Functional cases, one pass | 11/11 | 11/11 |
| First request, median TTFT | 3.411 s | 3.439 s |
| First request, median decode | 27.80 tok/s | 31.32 tok/s |
| Repeated prompt, median TTFT | 0.108 s | 0.103 s |
| Repeated prompt, median decode | 27.91 tok/s | 31.33 tok/s |
| Host swap at start → sampled peak | 0.00 → 4.58 GiB | 1.74 → 3.58 GiB |
| Increase in host swap to peak | 4.58 GiB | 1.84 GiB |

All six IQ2_M requests produced 256 tokens from 1,245 input tokens. Across three repetitions, first-request decode measured 31.30, 31.32 and 31.34 tok/s. The smaller model improved median decode by 13% with similar first-token latency. Both runs reached warning memory pressure. The IQ2_M server exited after testing and pressure returned to normal. These are sequential host-wide swap measurements with different starting states. IQ2_M is the better fit for the short, single-user text workload tested here. Longer sessions and the 4K retrieval task remain untested.
