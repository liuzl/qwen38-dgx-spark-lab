# Midsize Open-Weight Model Comparison Summary

## Functional Gate Pass Rates

| Model | Thinking | Overall | tool_calling | coding | reasoning | chinese | long_context | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `qwen38-27b` | `off` | 11/12 (92%) | 2/2 | 3/3 | 1/2 | 3/3 | 2/2 | — |
| `gemma-4-26b-a4b` | `off` | 12/12 (100%) | 2/2 | 3/3 | 2/2 | 3/3 | 2/2 | — |
| `inkling-2-mini` | `off` | 7/12 (58%) | 1/2 | 1/3 | 2/2 | 2/3 | 1/2 | thinking_leak=19 |
| `nemotron-35-lightning-30b` | `off` | 11/12 (92%) | 2/2 | 3/3 | 1/2 | 3/3 | 2/2 | — |

## Serving Performance (Medians across repetitions)

| Model | Thinking | 1K Cold TTFT (s) | 1K Warm TTFT (s) | 1K C1 Decode (tok/s) | 1K C4 Agg (tok/s) | 1K C8 Agg (tok/s) | 16K TTFT (s) | 16K Decode (tok/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen38-27b` | `off` | 7.060 | 0.127 | 16.5 | 16.4 | — | 267.861 | 7.6 |
| `gemma-4-26b-a4b` | `off` | 1.353 (-81% ▲) | 0.092 (-28% ▲) | 69.3 (+319% ▲) | 82.7 (+406% ▲) | — | 22.711 (-92% ▲) | 64.3 (+747% ▲) |
| `inkling-2-mini` | `off` | 1.993 (-72% ▲) | 0.084 (-34% ▲) | 32.2 (+95% ▲) | 43.9 (+168% ▲) | — | 26.573 (-90% ▲) | 30.8 (+306% ▲) |
| `nemotron-35-lightning-30b` | `off` | 0.894 (-87% ▲) | 0.022 (-82% ▲) | 109.8 (+564% ▲) | 126.7 (+674% ▲) | — | 14.314 (-95% ▲) | 100.5 (+1224% ▲) |
