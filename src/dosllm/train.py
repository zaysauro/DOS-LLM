"""Train DOS-LLM from a UTF-8 text corpus."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch

from dosllm.model import ByteTransformer, ModelConfig


def get_batch(data: torch.Tensor, batch_size: int, block_size: int, device: str):
    if len(data) <= block_size + 1:
        raise ValueError("Training corpus is too small for the selected context length.")
    starts = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in starts])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, config, batch_size, device):
    model.eval()
    results = {}
    for split, data in (("train", train_data), ("val", val_data)):
        losses = []
        for _ in range(10):
            x, y = get_batch(data, batch_size, config.block_size, device)
            _, loss = model(x, y)
            losses.append(loss.item())
        results[split] = sum(losses) / len(losses)
    model.train()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/seed_pt.txt"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/checkpoint.pt"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--width", type=int, default=64)
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1:
        parser.error("--steps and --batch-size must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    text = args.data.read_text(encoding="utf-8")
    raw = torch.tensor(list(text.encode("utf-8")), dtype=torch.long)
    split = max(1, int(len(raw) * 0.9))
    train_data, val_data = raw[:split], raw[split:]
    if len(val_data) <= args.block_size + 1:
        val_data = train_data

    config = ModelConfig(
        block_size=args.block_size, n_layer=args.layers, n_head=args.heads, n_embd=args.width
    )
    model = ByteTransformer(config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    parameter_count = sum(p.numel() for p in model.parameters())
    print(f"device={args.device} parameters={parameter_count:,} corpus_bytes={len(raw):,}")

    for step in range(1, args.steps + 1):
        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            metrics = estimate_loss(
                model, train_data, val_data, config, args.batch_size, args.device
            )
            print(f"step {step:>6} | train {metrics['train']:.4f} | val {metrics['val']:.4f}")
        x, y = get_batch(train_data, args.batch_size, config.block_size, args.device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"config": config.to_dict(), "model": model.cpu().state_dict(), "seed": args.seed},
        args.out,
    )
    print(f"checkpoint={args.out} bytes={args.out.stat().st_size:,}")


if __name__ == "__main__":
    main()
