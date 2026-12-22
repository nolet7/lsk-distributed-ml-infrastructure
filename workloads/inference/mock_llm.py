"""Deterministic CPU mock LLM.

This engine is a local stand-in for vLLM. It is labeled `cpu-mock-llm` in every
response and must never be reported as GPU or production LLM performance.
"""

from __future__ import annotations

import hashlib
import time
from typing import Iterator

ENGINE_NAME = "cpu-mock-llm"


def _tokens_for(prompt: str, max_tokens: int) -> list[str]:
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    vocab = [
        "platform",
        "model",
        "cpu",
        "local",
        "deterministic",
        "token",
        "inference",
        "mock",
        digest[:6],
        digest[6:12],
    ]
    count = max(1, min(max_tokens, 32))
    return [vocab[i % len(vocab)] for i in range(count)]


class MockLLM:
    engine = ENGINE_NAME
    device = "cpu"

    def generate(self, prompt: str, max_tokens: int = 16, temperature: float = 0.0) -> dict:
        started = time.perf_counter()
        tokens = _tokens_for(prompt, max_tokens)
        # Tiny sleep so latency metrics are non-zero but still CPU-local.
        time.sleep(0.002)
        text = " ".join(tokens)
        elapsed = time.perf_counter() - started
        return {
            "engine": ENGINE_NAME,
            "device": "cpu",
            "gpu": False,
            "text": text,
            "tokens": tokens,
            "prompt_tokens": max(1, len(prompt.split())),
            "completion_tokens": len(tokens),
            "latency_seconds": elapsed,
            "temperature": temperature,
            "disclaimer": "Deterministic CPU mock LLM; not vLLM and not GPU inference.",
        }

    def stream(self, prompt: str, max_tokens: int = 16) -> Iterator[str]:
        for token in _tokens_for(prompt, max_tokens):
            time.sleep(0.001)
            yield token
