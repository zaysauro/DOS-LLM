# DOS-LLM — Roadmap to 1.0

This is the execution plan from the current host-side prototype to a reproducible DOS release. A checkbox is complete only after implementation, automated verification, and recorded evidence.

## Product definition

DOS-LLM is a small language-model research project: train a byte-level causal Transformer from scratch, export a portable quantized model, and run inference on a 386+ DOS system with DPMI/32-bit memory. It is not intended to compete with modern general-purpose assistants.

- Primary target: 386+ PC, DOS, DPMI host, 32-bit protected-mode C runtime.
- Secondary target: modern Windows/macOS/Linux host reference runtime.
- Stretch target: highly constrained 16-bit demonstration; not required for 1.0.
- Distribution target: complete package below 1.44 MiB only if the measured release image genuinely fits.

## Current baseline (2026-12-09)

- [x] Repository specification and Python package scaffold.
- [x] Byte-level 256-value input representation.
- [x] Small decoder-only Transformer, causal attention, generation.
- [x] Training loop, checkpoint output, INT8 tensor export.
- [x] Unified CLI, model registry, offline Tk desktop prototype.
- [x] Initial model tests exist.
- [ ] Full test suite, deterministic training evidence, and CI quality gates.
- [ ] Stable model container; current export is tensors plus JSON.
- [ ] Native C inference runtime or DOS executable.
- [ ] Emulator parity, memory, speed, and final media-size evidence.

## Active implementation work

The branch `phase-0/host-stability` currently contains unverified Phase 0 fixes and the first Phase 1 implementation increment:

- Generation input validation and prompt immutability.
- Training batch boundary correction and strict train/validation separation.
- INT8 manifest newline correction.
- DOSLM v1 Python packer, strict reader, CLI commands, format specification, and initial corruption/round-trip tests.

These items remain unchecked in the phase gates until the pull-request CI matrix passes and the implementation is reviewed. The C runtime and DOS runtime have not started.

## Phase 0 — Stabilize the host implementation

Goal: make Python a trustworthy reference oracle.

- [ ] Test configuration validation, byte round trips, training batches, checkpoint save/load, generation edge cases, registry lifecycle, and CLI dispatch.
- [ ] Verify deterministic seeding on CPU and CUDA where available.
- [ ] Validate device names and report unavailable devices clearly.
- [ ] Validate corpus split sizes; never silently report training data as validation.
- [ ] Validate generation limits, top-k, temperature, and input dimensions.
- [ ] Ensure generation does not mutate caller-owned input tensors.
- [ ] Add a deterministic fixture corpus and CPU smoke-training test.
- [ ] Add lint, compile checks, and pytest to GitHub Actions.
- [ ] Test clean installation on Windows, macOS, and Linux.
- [ ] Record parameter count, checkpoint size, loss, and CPU generation speed.

Exit gate: clean install, passing CI, and a fresh checkout can train, save, reload, and generate.

## Phase 1 — Stable model artifact

Goal: one portable file readable by Python and C without PyTorch.

- [ ] Specify DOSLM magic bytes, format version, header length, flags, model configuration, tensor count, and payload length.
- [ ] Specify little-endian byte order, integer widths, tensor ordering, data types, shapes, alignment, and scale representation.
- [ ] Store quantized tensor payloads and per-tensor scales in the container.
- [ ] Include SHA-256, model provenance, corpus metadata, license, and tool version.
- [ ] Implement checkpoint-to-container conversion.
- [ ] Implement a strict Python reader with bounds, overflow, version, duplicate-name, shape, and checksum validation.
- [ ] Add corruption/truncation tests, golden artifacts, and a standalone binary-format specification.

Exit gate: deterministic round trips, malformed files rejected, specification and fixtures committed.

## Phase 2 — Portable C host runtime

Goal: implement the inference contract in C before DOS-specific work.

- [ ] Implement container I/O, tensor lookup, quantization, matrix operations, normalization, GELU, attention, embeddings, and generation.
- [ ] Start with a floating-point reference path if needed, then implement INT8 weight handling.
- [ ] Centralize memory ownership and bounded allocation.
- [ ] Implement greedy decoding first; add sampling only after parity.
- [ ] Build with strict compiler warnings.
- [ ] Add a CLI accepting model path, prompt bytes, token limit, and decoding mode.
- [ ] Add numerical-kernel tests and malformed-input tests.
- [ ] Compare C/Python logits with documented tolerances and compare greedy output.
- [ ] Run address and undefined-behavior sanitizers where supported.

Exit gate: C loads the same artifact and passes golden-vector parity and malformed-input tests.

## Phase 3 — Native DOS runtime

Goal: run the C runtime as a real DOS executable on a 386+ target.

- [ ] Pin OpenWatcom and the DOS extender/DPMI strategy after a minimal toolchain proof.
- [ ] Build and run a tiny C program under DOSBox-X or documented QEMU.
- [ ] Add reproducible build scripts and capture compiler/linker versions.
- [ ] Port the container reader and numerical kernels to the selected memory model.
- [ ] Implement DPMI allocation and explicit cleanup; do not assume a 64 KiB .COM segment can contain model weights.
- [ ] Provide DOS CLI diagnostics and stable error codes.
- [ ] Add emulator launch scripts and a clean test image.
- [ ] Run golden-vector and greedy-output parity inside the emulator.
- [ ] Test missing, truncated, corrupt, unsupported, and oversized inputs plus insufficient memory.
- [ ] Document hardware requirements and emulator limitations.

Exit gate: native DOS binary launches, loads the artifact, generates output, and passes golden vectors.

## Phase 4 — Optimization and measurement

- [ ] Measure executable/model/package size, conventional and extended memory, startup time, and generation speed.
- [ ] Profile before optimizing; add CPU-appropriate kernels.
- [ ] Reduce peak memory with safe buffer reuse.
- [ ] Test multiple model profiles and retain a smallest profile.
- [ ] Measure quantization error against FP32.
- [ ] Add reproducible benchmark scripts and machine-readable results.
- [ ] Establish minimum hardware and memory requirements.
- [ ] Re-evaluate the 1.44 MiB target; publish measured size and a realistic alternative if it cannot be met.

Exit gate: reproducible benchmarks, documented limits, no parity or safety regressions.

## Phase 5 — Packaging and 1.0 release

- [ ] Provide one reproducible workflow to train, export, build host C, and build DOS.
- [ ] Provide a legally clean sample corpus with provenance and license.
- [ ] Ship a sample model only when training recipe and provenance are reproducible.
- [ ] Document DOS boot/run instructions, emulator configuration, troubleshooting, and captured evidence.
- [ ] Add dependency inventory and license notices.
- [ ] Add release CI for Python, C, container validation, emulator tests, and size reporting.
- [ ] Test a release candidate from a clean machine or VM.
- [ ] Publish checksums, build instructions, limitations, benchmarks, and supported targets.
- [ ] Tag v1.0.0 only after all mandatory gates pass.

Exit gate: third parties can reproduce, verify, and run the release from a clean environment.

## Optional Phase 6 — 16-bit constrained demo

This is outside the 1.0 critical path.

- [ ] Define a radically smaller model and hard memory budget.
- [ ] Investigate streamed weights or external-memory layout.
- [ ] Build a genuine 16-bit executable with documented memory model.
- [ ] Demonstrate in an emulator and label reduced capability clearly.

## Definition of done

DOS-LLM 1.0 is complete only when Phases 0–5 pass their exit gates. A Python demo, INT8 tensor dump, Windows executable inside DOSBox, or DOS hello-world program is not native DOS inference.

## Working rules

1. Preserve main; use feature branches and merge only after CI and review.
2. Never mark work complete without a test, benchmark, artifact, or reproducible evidence.
3. Version incompatible binary-format changes.
4. Keep Python as the reference oracle.
5. Never include private user data or unlicensed corpora.
6. Prefer measured, reproducible capability over inflated claims.