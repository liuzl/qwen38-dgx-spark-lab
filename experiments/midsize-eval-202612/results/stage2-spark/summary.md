# Midsize Open-Weight Model Comparison Summary

## Functional Gate Pass Rates

| Model | Thinking | Overall | tool_calling | coding | reasoning | chinese | long_context | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `qwen38-27b` | `off` | 11/12 (92%) | 2/2 | 3/3 | 1/2 | 3/3 | 2/2 | — |
| `nemotron-35-lightning-30b` | `off` | 10/12 (83%) | 2/2 | 2/3 | 1/2 | 3/3 | 2/2 | — |

## Serving Performance (Medians across repetitions)

| Model | Thinking | 1K Cold TTFT (s) | 1K Warm TTFT (s) | 1K C1 Decode (tok/s) | 1K C4 Agg (tok/s) | 1K C8 Agg (tok/s) | 16K TTFT (s) | 16K Decode (tok/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen38-27b` | `off` | 0.666 | 0.535 | 30.3 | 78.2 | 109.9 | 11.961 | 33.4 |
| `nemotron-35-lightning-30b` | `off` | 0.196 (-71% ▲) | 0.194 (-64% ▲) | 80.0 (+164% ▲) | 172.6 (+121% ▲) | 233.0 (+112% ▲) | 2.643 (-78% ▲) | 78.5 (+135% ▲) |
