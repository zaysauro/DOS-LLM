# DOSLM binary container — version 1

This document specifies the portable model container consumed by host and DOS runtimes. All multibyte integers are little-endian. The format is independent of PyTorch serialization.

## Header (64 bytes)

| Offset | Size | Type | Meaning |
|---:|---:|---|---|
| 0 | 8 | bytes | Magic: `DOSLM\r\n\x1a` |
| 8 | 2 | u16 | Format version: 1 |
| 10 | 2 | u16 | Header size: 64 |
| 12 | 4 | u32 | Flags; must be zero in v1 |
| 16 | 4 | u32 | UTF-8 JSON metadata length |
| 20 | 4 | u32 | Tensor record count |
| 24 | 4 | u32 | Reserved; must be zero |
| 28 | 8 | u64 | Tensor payload length |
| 36 | 32 | bytes | SHA-256 of metadata bytes concatenated with payload |

The header is followed immediately by metadata and then tensor payload. Total file length must equal 64 + metadata_length + payload_length; trailing bytes are invalid.

## Metadata

Metadata is UTF-8 JSON. Version 1 defines format (DOSLM), format_version (1), architecture (byte-transformer-v1), model config, quantization (symmetric-per-tensor-int8), aliases, provenance, and an ordered tensors array.

Each tensor record has name, dtype (int8), shape (positive dimensions), scale (finite positive float), offset (byte offset relative to payload start), and nbytes (product of dimensions). Tensor records must be unique and contiguous, ordered without gaps or overlap. Quantized values are signed two's-complement INT8. Dequantization is weight = q * scale.

## Integrity and parser requirements

- Verify SHA-256 before trusting metadata or tensor bytes.
- Reject unknown versions, non-zero flags/reserved fields, invalid lengths, oversized metadata, duplicate tensor names, invalid shapes/scales, non-contiguous offsets, and unreferenced payload bytes.
- Never allocate based on unchecked dimensions or lengths.
- Version 1 uses a 16 MiB metadata cap and a 100,000 tensor-record cap.
- An incompatible change requires a new format version; do not reinterpret v1 fields.

## Scope

The Python packer and strict reader implement the v1 contract. This is not yet proof of C/DOS interoperability; host C and DOS parsers must pass the same golden fixtures before the format is considered portable in practice.