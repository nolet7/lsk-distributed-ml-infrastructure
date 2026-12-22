#!/usr/bin/env python3
"""CPU/local inference benchmark. Results are labeled CPU/local and are not GPU numbers."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100) * (len(ordered) - 1)))))
    return ordered[idx]


def bench_chat(base: str, token: str, n: int, concurrency: int, max_tokens: int) -> dict:
    headers = {"Authorization": f"Bearer {token}"}
    latencies: list[float] = []
    ttfts: list[float] = []
    errors = 0
    tokens = 0

    def one(_i: int) -> tuple[float, float, int, bool]:
        started = time.perf_counter()
        ttft = 0.0
        try:
            with httpx.Client(timeout=30) as client:
                with client.stream(
                    "POST",
                    f"{base}/v1/chat/completions",
                    headers=headers,
                    json={
                        "model": "cpu-mock-llm",
                        "messages": [{"role": "user", "content": "benchmark cpu mock"}],
                        "max_tokens": max_tokens,
                        "stream": True,
                    },
                ) as response:
                    first = True
                    count = 0
                    for line in response.iter_lines():
                        if not line:
                            continue
                        if first and line.startswith("data:") and "[DONE]" not in line:
                            ttft = time.perf_counter() - started
                            first = False
                        if line.startswith("data:") and "[DONE]" not in line:
                            count += 1
            elapsed = time.perf_counter() - started
            return elapsed, ttft or elapsed, count, False
        except Exception:
            return time.perf_counter() - started, 0.0, 0, True

    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(one, i) for i in range(n)]
        for fut in as_completed(futures):
            elapsed, ttft, count, err = fut.result()
            latencies.append(elapsed * 1000)
            ttfts.append(ttft * 1000)
            tokens += count
            errors += int(err)
    wall = time.perf_counter() - wall_start
    return {
        "profile": "cpu-local",
        "engine": "cpu-mock-llm",
        "gpu": False,
        "disclaimer": "Measured on local CPU with a deterministic mock LLM. Not vLLM and not GPU performance.",
        "requests": n,
        "concurrency": concurrency,
        "errors": errors,
        "error_rate": errors / max(n, 1),
        "wall_seconds": wall,
        "rps": n / max(wall, 1e-9),
        "output_tokens": tokens,
        "output_tokens_per_sec": tokens / max(wall, 1e-9),
        "e2e_latency_ms": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "mean": statistics.mean(latencies) if latencies else 0.0,
        },
        "ttft_ms": {
            "p50": percentile(ttfts, 50),
            "p95": percentile(ttfts, 95),
            "mean": statistics.mean(ttfts) if ttfts else 0.0,
        },
        "inter_token_latency_ms_estimate": (
            (statistics.mean(latencies) - statistics.mean(ttfts)) / max(max_tokens, 1) if latencies else 0.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8082")
    parser.add_argument("--control", default="http://127.0.0.1:8080")
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--output", default=str(ROOT / "benchmarks" / "results" / "cpu-local.json"))
    args = parser.parse_args()
    token = httpx.post(
        f"{args.control}/v1/auth/token",
        json={"username": "developer", "password": "developer-local"},
        timeout=10,
    ).json()["access_token"]
    result = bench_chat(args.base, token, args.requests, args.concurrency, args.max_tokens)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
