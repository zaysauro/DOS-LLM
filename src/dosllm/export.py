"""Export model tensors as per-tensor INT8 plus JSON metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dosllm.model import ByteTransformer, ModelConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/checkpoint.pt"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/dosllm-int8"))
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = ModelConfig(**checkpoint["config"])
    model = ByteTransformer(config)
    model.load_state_dict(checkpoint["model"])
    args.out.mkdir(parents=True, exist_ok=True)

    manifest = {
        "format": "DOSLLM-INT8-TENSORS",
        "format_version": 1,
        "architecture": "byte-transformer-v1",
        "config": config.to_dict(),
        "quantization": "symmetric per-tensor signed int8; scale=max(abs(weight))/127",
        "aliases": {"lm_head.weight": "token_embedding.weight"},
        "tensors": {},
        "warning": "Research export; not yet the final DOS runtime container.",
    }
    total_bytes = 0
    for name, tensor in model.state_dict().items():
        # The causal mask is a deterministic runtime buffer, not a learned tensor.
        # The language-model head shares storage with the token embedding.
        if name.endswith("causal_mask") or name == "lm_head.weight":
            continue
        if not tensor.is_floating_point():
            continue
        data = tensor.detach().cpu().float().contiguous()
        maximum = float(data.abs().max())
        scale = maximum / 127.0 if maximum > 0 else 1.0
        quantized = torch.clamp(torch.round(data / scale), -127, 127).to(torch.int8)
        filename = name.replace(".", "__") + ".i8"
        payload = quantized.numpy().tobytes()
        (args.out / filename).write_bytes(payload)
        total_bytes += len(payload)
        manifest["tensors"][name] = {
            "file": filename,
            "shape": list(data.shape),
            "scale": scale,
            "elements": data.numel(),
            "bytes": len(payload),
        }

    manifest["tensor_payload_bytes"] = total_bytes
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8"
    )
    print(f"export={args.out} tensor_payload_bytes={total_bytes:,}")


if __name__ == "__main__":
    main()
