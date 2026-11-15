"""Generate text from a DOS-LLM PyTorch checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dosllm.model import ByteTransformer, ModelConfig


def load_checkpoint(path: Path, device: str):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = ModelConfig(**checkpoint["config"])
    model = ByteTransformer(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/checkpoint.pt"))
    parser.add_argument("--prompt", default="A inteligência artificial")
    parser.add_argument("--tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model = load_checkpoint(args.checkpoint, args.device)
    prompt = torch.tensor([list(args.prompt.encode("utf-8"))], dtype=torch.long, device=args.device)
    output = model.generate(prompt, args.tokens, args.temperature, args.top_k)
    print(bytes(output[0].tolist()).decode("utf-8", errors="replace"))


if __name__ == "__main__":
    main()
