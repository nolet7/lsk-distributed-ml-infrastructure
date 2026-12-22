#!/usr/bin/env python3
"""Optional transformer fine-tuning / inference-prep workload.

Uses a tiny randomly initialized GPT-style module by default so CI can run
without downloading weights. When TRANSFORMER_MODEL_ID is set and the Hub is
reachable, a small public model (for example sshleifer/tiny-gpt2, MIT) can be
loaded. GPU is used only when CUDA is present.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch import nn


class TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 128, d_model: int = 64, nhead: int = 4, layers: int = 2) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.lm_head = nn.Linear(d_model, vocab)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(self.embed(tokens))
        return self.lm_head(hidden)


def run_finetune(output_dir: Path, steps: int = 20, batch_size: int = 4, seq_len: int = 16) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = os.getenv("TRANSFORMER_MODEL_ID", "")
    source = "local-tiny-transformer"
    license_name = "internal-demo"
    model: nn.Module
    if model_id:
        try:
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(model_id)
            source = model_id
            license_name = os.getenv("TRANSFORMER_MODEL_LICENSE", "see-model-card")
        except Exception as exc:  # noqa: BLE001
            model = TinyCausalLM()
            source = f"local-tiny-transformer (hub load failed: {exc})"
    else:
        model = TinyCausalLM()

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    started = time.time()
    losses: list[float] = []
    model.train()
    vocab = 128
    for _step in range(steps):
        tokens = torch.randint(0, vocab, (batch_size, seq_len), device=device)
        logits = model(tokens) if isinstance(model, TinyCausalLM) else model(tokens).logits
        loss = nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    weights_path = output_dir / "transformer.safetensors"
    from safetensors.torch import save_file

    save_file(model.state_dict(), str(weights_path))
    report = {
        "source": source,
        "license": license_name,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "steps": steps,
        "final_loss": losses[-1] if losses else None,
        "duration_seconds": time.time() - started,
        "note": "CPU demo unless CUDA is actually available; not a production LLM fine-tune.",
    }
    (output_dir / "transformer_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(run_finetune(Path(args.output), steps=args.steps), indent=2))


if __name__ == "__main__":
    main()
