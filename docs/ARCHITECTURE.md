# Architecture

## Training and inference split

The host-side Python implementation is the reference implementation. It trains a decoder-only Transformer with a 256-entry byte vocabulary. UTF-8 text is converted to bytes, so Portuguese accents are represented by their UTF-8 byte sequences.

The first model is intentionally small: 2 Transformer blocks, 4 attention heads, 64 hidden dimensions, and a 128-byte context by default. Parameter count is calculated at runtime.

## Byte-level trade-offs

A fixed 256-token vocabulary avoids tokenizer training and makes the first binary interface simple. The trade-off is longer sequences for non-ASCII text and lower semantic efficiency than subword tokenization.

## Quantization

The initial exporter writes each floating-point state tensor as signed INT8 with a symmetric per-tensor scale:

- q = clamp(round(w / scale), -127, 127)
- scale = max(abs(w)) / 127

The exported tensors are a research interchange format, not yet directly loadable by a DOS executable. A later versioned container must define tensor ordering, dimensions, byte order, alignment, checksums, and inference-specific handling of normalization and nonlinearities.

## Portable model container

The first binary interchange implementation is DOSLM v1, specified in [DOSLM_FORMAT_V1.md](DOSLM_FORMAT_V1.md). It contains a fixed 64-byte little-endian header, UTF-8 JSON metadata, contiguous signed INT8 tensor payloads, per-tensor scales, and a SHA-256 digest covering metadata plus payload. The Python packer and strict reader are implemented in `dosllm.container_format`; cross-language compatibility remains unproven until the C runtime consumes the same golden artifacts.

## DOS execution target

A conventional 16-bit .COM program has a 64 KiB code/data/stack segment. The intended first practical target is 386+ DOS with DPMI/32-bit memory support. Candidate toolchains include OpenWatcom and a DOS extender. Toolchain choice will be locked after a minimal compile-and-run proof under DOSBox/QEMU.

## Required parity tests

1. Same input bytes and model artifact on Python and C.
2. Compare logits within a documented tolerance after quantization.
3. Compare greedy next-byte output.
4. Test truncated, corrupt, wrong-version, and wrong-dimension model files.
5. Record peak memory and tokens/second in the emulator.
