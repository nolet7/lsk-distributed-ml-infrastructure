# Benchmark report (CPU / local)

These numbers were measured on the local CPU profile with `benchmarks/run_cpu_benchmark.py` against `cpu-mock-llm`. They are **not** GPU or vLLM results.

| Metric | Measured value |
| --- | --- |
| Requests | 40 |
| Concurrency | 4 |
| Errors | 0 |
| Error rate | 0.0 |
| Wall time | 0.846 s |
| RPS | 47.29 |
| Output tokens | 320 |
| Output tokens/sec | 378.30 |
| E2E latency p50 | 88.48 ms |
| E2E latency p95 | 112.53 ms |
| TTFT p50 | 65.15 ms |
| TTFT p95 | 84.27 ms |
| Inter-token latency estimate | 2.53 ms |

## Tabular training / holdout (CPU, Ray Train, 8 epochs)

From the real e2e run:

- validation / holdout accuracy: **0.5875**
- F1: **0.5742**
- AUC: **0.6895**
- holdout rows: 320

Promotion gates for this CPU baseline are accuracy ≥ 0.55 and F1 ≥ 0.50.

## Tradeoffs (design notes, not measured GPU results)

- Continuous batching and prefix caching matter for vLLM on GPU; the mock engine does neither.
- Quantization and tensor parallelism apply to GPU LLM serving, not this CPU mock.
- Context length and batch size dominate GPU memory; the local mock caps `max_tokens` at 256.
