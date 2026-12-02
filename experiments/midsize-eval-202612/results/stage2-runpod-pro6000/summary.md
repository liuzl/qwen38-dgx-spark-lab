# Midsize Open-Weight Model Comparison Summary

## Functional Gate Pass Rates

| Model | Thinking | Overall | tool_calling | coding | reasoning | chinese | long_context | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `qwen38-27b` | `off` | 11/12 (92%) | 2/2 | 3/3 | 1/2 | 3/3 | 2/2 | — |
| `gemma-4-26b-a4b` | `off` | 12/12 (100%) | 2/2 | 3/3 | 2/2 | 3/3 | 2/2 | — |
| `inkling-2-mini` | `off` | 6/12 (50%) | 2/2 | 2/3 | 2/2 | 0/3 | 0/2 | thinking_leak=57 |
| `nemotron-35-lightning-30b` | `off` | 10/12 (83%) | 2/2 | 2/3 | 1/2 | 3/3 | 2/2 | — |

## Serving Performance (Medians across repetitions)

| Model | Thinking | 1K Cold TTFT (s) | 1K Warm TTFT (s) | 1K C1 Decode (tok/s) | 1K C4 Agg (tok/s) | 1K C8 Agg (tok/s) | 16K TTFT (s) | 16K Decode (tok/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen38-27b` | `off` | 0.080 | 0.081 | 65.9 | 233.2 | 431.2 | 1.149 | 65.0 |
| `gemma-4-26b-a4b` | `off` | 0.066 (-17% ▲) | 0.036 (-56% ▲) | 137.1 (+108% ▲) | 351.3 (+51% ▲) | 596.3 (+38% ▲) | 0.894 (-22% ▲) | 132.5 (+104% ▲) |
| `inkling-2-mini` | `off` | 0.078 (-3% ▲) | 0.032 (-61% ▲) | 158.9 (+141% ▲) | 407.0 (+75% ▲) | 631.1 (+46% ▲) | 0.702 (-39% ▲) | 151.2 (+133% ▲) |
| `nemotron-35-lightning-30b` | `off` | 0.048 (-40% ▲) | 0.049 (-40% ▲) | 345.9 (+425% ▲) | 828.5 (+255% ▲) | 1265.0 (+193% ▲) | 0.500 (-56% ▲) | 342.9 (+428% ▲) |
