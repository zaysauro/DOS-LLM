"""Train DOS-LLM from a UTF-8 text corpus or a named JSON profile."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from dosllm.model import ByteTransformer, ModelConfig


def get_batch(data: torch.Tensor, batch_size: int, block_size: int, device: str):
    if len(data) <= block_size + 1:
        raise ValueError("Training corpus is too small for the selected context length.")
    starts = torch.randint(len(data) - block_size, (batch_size,))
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
    parser.add_argument("--profile", type=Path, help="JSON model profile from profiles/")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--heads", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    args = parser.parse_args()

    profile = {}
    if args.profile:
        profile = json.loads(args.profile.read_text(encoding="utf-8"))
    model_profile = profile.get("model", {})
    training_profile = profile.get("training", {})

    def choose(cli_value, section, key, fallback):
        return cli_value if cli_value is not None else section.get(key, fallback)

    data_path = choose(args.data, profile, "data", Path("data/seed_pt.txt"))
    out_path = choose(args.out, profile, "output", Path("artifacts/checkpoint.pt"))
    data_path, out_path = Path(data_path), Path(out_path)
    steps = choose(args.steps, training_profile, "steps", 1000)
    batch_size = choose(args.batch_size, training_profile, "batch_size", 32)
    block_size = choose(args.block_size, model_profile, "block_size", 128)
    learning_rate = choose(args.learning_rate, training_profile, "learning_rate", 3e-4)
    eval_interval = choose(args.eval_interval, training_profile, "eval_interval", 100)
    seed = choose(args.seed, training_profile, "seed", 42)
    layers = choose(args.layers, model_profile, "n_layer", 2)
    heads = choose(args.heads, model_profile, "n_head", 4)
    width = choose(args.width, model_profile, "n_embd", 64)

    if steps < 1 or batch_size < 1 or eval_interval < 1:
        parser.error("steps, batch-size, and eval-interval must be positive")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    text = data_path.read_text(encoding="utf-8")
    raw = torch.tensor(list(text.encode("utf-8")), dtype=torch.long)
    if len(raw) < block_size * 2 + 4:
        raise ValueError("Corpus is too small. Add more text before training.")
    minimum_split = block_size + 2
    split = min(max(minimum_split, int(len(raw) * 0.9)), len(raw) - minimum_split)
    if split < minimum_split or len(raw) - split < minimum_split:
        raise ValueError("Corpus must provide at least block_size + 2 bytes for both train and validation.")
    train_data, val_data = raw[:split], raw[split:]

    config = ModelConfig(
        block_size=block_size, n_layer=layers, n_head=heads, n_embd=width
    )
    model = ByteTransformer(config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    parameter_count = sum(p.numel() for p in model.parameters())
    print(
        f"profile={profile.get('name', 'custom')} device={args.device} "
        f"parameters={parameter_count:,} corpus_bytes={len(raw):,}"
    )

    for step in range(1, steps + 1):
        if step == 1 or step % eval_interval == 0 or step == steps:
            metrics = estimate_loss(
                model, train_data, val_data, config, batch_size, args.device
            )
            print(f"step {step:>6} | train {metrics['train']:.4f} | val {metrics['val']:.4f}")
        x, y = get_batch(train_data, batch_size, config.block_size, args.device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": config.to_dict(),
            "model": model.cpu().state_dict(),
            "seed": seed,
            "profile": profile.get("name", "custom"),
        },
        out_path,
    )
    print(f"checkpoint={out_path} bytes={out_path.stat().st_size:,}")


if __name__ == "__main__":
    main()
