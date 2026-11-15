# DOS-LLM

**A tiny language model trained from scratch, with a path to native DOS execution.**

DOS-LLM is an educational project for training a small byte-level causal Transformer and progressively bringing inference to memory-constrained DOS systems.

> Status: Phase 1 — host-side training and generation scaffold. The native DOS inference engine and physical floppy-size release are not yet implemented. Target sizes are goals, not achieved results.

## Goals

- Train our own model from a documented corpus; do not ship somebody else's pretrained weights.
- Keep the architecture small, inspectable, and reproducible.
- Export quantized model artifacts and measure their actual size.
- Build a C inference runtime for DOS-compatible targets.
- Validate with automated tests and DOSBox/QEMU.
- Target a complete distributable (executable + tokenizer + weights + metadata) below 1.44 MiB.

## Important DOS memory distinction

A conventional 16-bit DOS `.COM` program has a single 64 KiB segment for code, data, and stack. A model artifact of several hundred KiB cannot simply be loaded into that address space. The primary practical target is **386+ DOS with DPMI/32-bit memory support** (for example, a DOS extender). A separate tiny 16-bit demo may be possible with a much smaller model or streamed data.

## Initial model

| Setting | Default |
|---|---:|
| Tokenization | UTF-8 bytes (256-token vocabulary) |
| Architecture | Decoder-only causal Transformer |
| Layers | 2 |
| Attention heads | 4 |
| Embedding width | 64 |
| Context | 128 bytes |
| Training | From scratch |
| Quantization | Per-tensor INT8 export |

This is a byte-level research model, not a modern general-purpose assistant. It learns statistical continuations from its corpus; factual performance depends on training data and evaluation.

## Quick start

See [Installation](docs/INSTALLATION.md) for Windows, macOS, and Linux setup. Python 3.10+ is required for source installs; PyTorch is the training and host-inference dependency.

After installation, open the desktop chat with `dosllm desktop`, or use the unified `dosllm` command in a terminal:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"

dosllm train --data data/seed_pt.txt --steps 1000
dosllm generate --checkpoint artifacts/checkpoint.pt --prompt "A inteligência artificial"
dosllm export --checkpoint artifacts/checkpoint.pt --out artifacts/dosllm-int8\ndosllm models import artifacts/checkpoint.pt --id general-pt\ndosllm models list\ndosllm desktop
```

Smoke test: `python -m dosllm.train --steps 20 --eval-interval 10`.

## Offline desktop use\n\nThe desktop app runs inference locally and does not call an online AI API. Import a compatible checkpoint with `dosllm models import FILE.pt`, then run `dosllm desktop` and select the model. Models are stored under `~/.dosllm/models` (or `%USERPROFILE%\\.dosllm\\models` on Windows); set `DOSLLM_HOME` to move this directory. The app currently requires a trained DOS-LLM checkpoint: the repository seed corpus is a development sample, not a useful pretrained assistant. First launch and model generation work offline once Python/PyTorch and a checkpoint are installed.\n\n## Layout

- `src/dosllm/`: model, training, generation, export
- `data/`: small documented starter corpus
- `docs/`: architecture and DOS porting notes
- `dos/`: future native DOS runtime
- `tests/`: automated tests
- `artifacts/`: generated locally; not committed

## Data policy

The starter corpus is original project text. Before adding data, record source, license, language, acquisition date, and preprocessing in `data/README.md`. Do not add private personal data or copyrighted corpora without a clear legal basis.

## Roadmap

- [x] Project specification and repository structure
- [x] Small causal Transformer and byte tokenizer (fixed byte mapping)
- [x] Training, sampling, checkpointing, and INT8 tensor export
- [ ] Unit tests and reproducible smoke training
- [ ] Versioned binary model container with checksums
- [ ] C reference inference on the host
- [ ] DOS 32-bit/DPMI runtime and OpenWatcom build
- [ ] DOSBox/QEMU regression suite
- [ ] Memory, latency, and artifact-size benchmarks
- [ ] 1.44 MiB release candidate and floppy image
- [ ] Optional 16-bit constrained demo

## License

MIT. See [LICENSE](LICENSE).
