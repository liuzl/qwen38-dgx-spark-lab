# Midsize Open-Weight Model Comparison Summary

## Functional Gate Pass Rates

| Model | Thinking | Overall | tool_calling | coding | reasoning | chinese | long_context | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `qwen38-27b` | `off` | 11/12 (92%) | 2/2 | 3/3 | 1/2 | 3/3 | 2/2 | — |
| `gemma-4-26b-a4b` | `off` | 12/12 (100%) | 2/2 | 3/3 | 2/2 | 3/3 | 2/2 | — |
| `gemma-4-26b-a4b-nvfp4` | `off` | 12/12 (100%) | 2/2 | 3/3 | 2/2 | 3/3 | 2/2 | — |
| `nemotron-35-lightning-30b` | `off` | 10/12 (83%) | 2/2 | 2/3 | 1/2 | 3/3 | 2/2 | — |
| `nemotron-35-lightning-30b-dspark` | `off` | 9/12 (75%) | 2/2 | 2/3 | 1/2 | 2/3 | 2/2 | — |

## Serving Performance (Medians across repetitions)

| Model | Thinking | 1K Cold TTFT (s) | 1K Warm TTFT (s) | 1K C1 Decode (tok/s) | 1K C4 Agg (tok/s) | 1K C8 Agg (tok/s) | 16K TTFT (s) | 16K Decode (tok/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen38-27b` | `off` | 0.666 | 0.535 | 30.3 | 78.2 | 109.9 | 11.961 | 33.4 |
| `gemma-4-26b-a4b` | `off` | 0.353 (-47% ▲) | 0.174 (-68% ▲) | 23.9 (-21% ▼) | 69.2 (-12% ▼) | 98.0 (-11% ▼) | 5.279 (-56% ▲) | 23.1 (-31% ▼) |
| `gemma-4-26b-a4b-nvfp4` | `off` | 0.187 (-72% ▲) | 0.080 (-85% ▲) | 30.0 (-1% ▼) | 106.8 (+37% ▲) | 175.0 (+59% ▲) | 2.902 (-76% ▲) | 29.2 (-13% ▼) |
| `nemotron-35-lightning-30b` | `off` | 0.196 (-71% ▲) | 0.194 (-64% ▲) | 80.0 (+164% ▲) | 172.6 (+121% ▲) | 233.0 (+112% ▲) | 2.643 (-78% ▲) | 78.5 (+135% ▲) |
| `nemotron-35-lightning-30b-dspark` | `off` | 0.220 (-67% ▲) | 0.222 (-59% ▲) | 115.5 (+281% ▲) | 203.5 (+160% ▲) | 286.0 (+160% ▲) | 2.649 (-78% ▲) | 111.1 (+232% ▲) |
