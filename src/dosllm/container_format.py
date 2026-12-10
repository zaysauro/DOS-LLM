"""Versioned, checksummed DOS-LLM binary model container."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

import torch

from dosllm.model import ByteTransformer, ModelConfig

MAGIC = b"DOSLM\r\n\x1a"
FORMAT_VERSION = 1
HEADER = struct.Struct("<8sHHIIIQ32s")
MAX_METADATA_BYTES = 16 * 1024 * 1024
MAX_TENSORS = 100_000


class ContainerError(ValueError):
    """Raised when a DOS-LLM model container is malformed or unsupported."""


def _canonical_json(value: dict[str, Any]) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def pack_checkpoint(checkpoint_path: Path, output_path: Path) -> dict[str, Any]:
    """Quantize a trusted local checkpoint and write a DOSLM v1 container."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "config" not in checkpoint or "model" not in checkpoint:
        raise ContainerError("Checkpoint must contain config and model entries.")

    config = ModelConfig(**checkpoint["config"])
    config.validate()
    model = ByteTransformer(config)
    model.load_state_dict(checkpoint["model"], strict=True)

    payload_parts: list[bytes] = []
    tensor_records: list[dict[str, Any]] = []
    offset = 0
    for name, tensor in sorted(model.state_dict().items()):
        if name.endswith("causal_mask") or name == "lm_head.weight":
            continue
        if not tensor.is_floating_point():
            continue
        values = tensor.detach().cpu().float().contiguous()
        maximum = float(values.abs().max())
        scale = maximum / 127.0 if maximum > 0 else 1.0
        quantized = torch.clamp(torch.round(values / scale), -127, 127).to(torch.int8)
        raw = quantized.numpy().tobytes(order="C")
        shape = list(values.shape)
        tensor_records.append(
            {
                "name": name,
                "dtype": "int8",
                "shape": shape,
                "scale": scale,
                "offset": offset,
                "nbytes": len(raw),
            }
        )
        payload_parts.append(raw)
        offset += len(raw)

    payload = b"".join(payload_parts)
    metadata = {
        "format": "DOSLM",
        "format_version": FORMAT_VERSION,
        "architecture": "byte-transformer-v1",
        "config": config.to_dict(),
        "quantization": "symmetric-per-tensor-int8",
        "aliases": {"lm_head.weight": "token_embedding.weight"},
        "provenance": {
            "source_checkpoint": checkpoint_path.name,
            "profile": str(checkpoint.get("profile", "custom")),
            "seed": checkpoint.get("seed"),
        },
        "tensors": tensor_records,
    }
    metadata_bytes = _canonical_json(metadata)
    if len(metadata_bytes) > MAX_METADATA_BYTES:
        raise ContainerError("Metadata exceeds the format size limit.")
    digest = hashlib.sha256(metadata_bytes + payload).digest()
    header = HEADER.pack(
        MAGIC,
        FORMAT_VERSION,
        HEADER.size,
        0,
        len(metadata_bytes),
        len(tensor_records),
        len(payload),
        digest,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(header + metadata_bytes + payload)
    return {
        "path": str(output_path),
        "bytes": output_path.stat().st_size,
        "tensor_count": len(tensor_records),
        "payload_bytes": len(payload),
        "sha256": digest.hex(),
    }


def read_container(path: Path) -> dict[str, Any]:
    """Read and fully validate a DOSLM v1 container."""
    raw = path.read_bytes()
    if len(raw) < HEADER.size:
        raise ContainerError("File is shorter than the DOSLM header.")

    magic, version, header_size, flags, metadata_len, tensor_count, payload_len, digest = (
        HEADER.unpack_from(raw)
    )
    if magic != MAGIC:
        raise ContainerError("Invalid DOSLM magic signature.")
    if version != FORMAT_VERSION:
        raise ContainerError(f"Unsupported DOSLM format version: {version}.")
    if header_size != HEADER.size:
        raise ContainerError("Unexpected DOSLM header size.")
    if flags != 0:
        raise ContainerError("Unsupported non-zero header flags.")
    if metadata_len > MAX_METADATA_BYTES:
        raise ContainerError("Metadata exceeds the format size limit.")
    if tensor_count < 1 or tensor_count > MAX_TENSORS:
        raise ContainerError("Tensor count is outside the supported format limits.")

    expected_size = HEADER.size + metadata_len + payload_len
    if expected_size != len(raw):
        raise ContainerError("File length does not match header metadata.")

    metadata_start = HEADER.size
    payload_start = metadata_start + metadata_len
    metadata_bytes = raw[metadata_start:payload_start]
    payload = raw[payload_start:]
    if hashlib.sha256(metadata_bytes + payload).digest() != digest:
        raise ContainerError("DOSLM SHA-256 checksum mismatch.")

    try:
        metadata = json.loads(metadata_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ContainerError(f"Invalid UTF-8 JSON metadata: {exc}") from exc

    if not isinstance(metadata, dict):
        raise ContainerError("Metadata root must be a JSON object.")
    if metadata.get("format") != "DOSLM" or metadata.get("format_version") != version:
        raise ContainerError("Metadata format/version does not match the binary header.")
    if metadata.get("architecture") != "byte-transformer-v1":
        raise ContainerError("Unsupported model architecture.")
    if metadata.get("quantization") != "symmetric-per-tensor-int8":
        raise ContainerError("Unsupported quantization scheme.")
    try:
        config = ModelConfig(**metadata["config"])
        config.validate()
    except (KeyError, TypeError, ValueError) as exc:
        raise ContainerError(f"Invalid model configuration: {exc}") from exc

    records = metadata.get("tensors")
    if not isinstance(records, list) or len(records) != tensor_count:
        raise ContainerError("Tensor table length does not match header tensor count.")

    tensors: dict[str, bytes] = {}
    expected_offset = 0
    for record in records:
        if not isinstance(record, dict):
            raise ContainerError("Tensor entry must be a JSON object.")
        try:
            name = record["name"]
            dtype = record["dtype"]
            shape = record["shape"]
            scale = record["scale"]
            offset = record["offset"]
            nbytes = record["nbytes"]
        except KeyError as exc:
            raise ContainerError(f"Tensor entry is missing {exc.args[0]}.") from exc

        if not isinstance(name, str) or not name or name in tensors:
            raise ContainerError("Tensor names must be non-empty and unique.")
        if dtype != "int8":
            raise ContainerError(f"Unsupported tensor dtype for {name}: {dtype}.")
        if not isinstance(shape, list) or not shape or any(
            not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0 for dim in shape
        ):
            raise ContainerError(f"Invalid tensor shape for {name}.")
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
            raise ContainerError(f"Invalid quantization scale for {name}.")
        if not isinstance(offset, int) or isinstance(offset, bool) or offset != expected_offset:
            raise ContainerError(f"Invalid or non-contiguous tensor offset for {name}.")
        element_count = math.prod(shape)
        if not isinstance(nbytes, int) or isinstance(nbytes, bool) or nbytes != element_count:
            raise ContainerError(f"Tensor byte count does not match shape for {name}.")
        end = offset + nbytes
        if end > len(payload):
            raise ContainerError(f"Tensor payload is truncated for {name}.")
        tensors[name] = payload[offset:end]
        expected_offset = end

    if expected_offset != len(payload):
        raise ContainerError("Unreferenced bytes remain at the end of the tensor payload.")

    return {
        "metadata": metadata,
        "tensors": tensors,
        "payload_bytes": len(payload),
        "sha256": digest.hex(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack or inspect DOS-LLM binary model containers.")
    sub = parser.add_subparsers(dest="command", required=True)
    pack = sub.add_parser("pack", help="convert a checkpoint or inspect a DOSLM file")
    pack.add_argument("action", nargs="?", choices=("inspect",))
    pack.add_argument("container", nargs="?", type=Path)
    pack.add_argument("--checkpoint", type=Path)
    pack.add_argument("--out", type=Path)
    inspect = sub.add_parser("inspect", help="validate and summarize a DOSLM container")
    inspect.add_argument("inspect_container", type=Path)
    args = parser.parse_args()

    if args.command == "pack" and args.action == "inspect":
        if args.container is None or args.checkpoint is not None or args.out is not None:
            parser.error("usage: dosllm pack inspect CONTAINER")
        result = read_container(args.container)
    elif args.command == "pack":
        if args.action is not None or args.container is not None:
            parser.error("unexpected positional argument; use 'pack inspect CONTAINER' to inspect")
        if args.checkpoint is None or args.out is None:
            parser.error("pack requires --checkpoint and --out")
        result = pack_checkpoint(args.checkpoint, args.out)
        print(
            f"container={result['path']} bytes={result['bytes']:,} "
            f"tensors={result['tensor_count']} payload_bytes={result['payload_bytes']:,} "
            f"sha256={result['sha256']}"
        )
        return
    else:
        result = read_container(args.inspect_container)

    config = result["metadata"]["config"]
    print(
        f"valid DOSLM v{FORMAT_VERSION} | tensors={len(result['tensors'])} "
        f"payload_bytes={result['payload_bytes']:,} config={config} "
        f"sha256={result['sha256']}"
    )


if __name__ == "__main__":
    main()
