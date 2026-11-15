# Multiple specialized models

DOS-LLM is one codebase and one inference engine, but it can contain many independently trained models. Each model has its own corpus, checkpoint, quantized export, evaluation report, and version.

## Initial profiles

- `general_pt.json`: general Portuguese baseline.
- `code_pt.json`: programming and technical material.
- `math_pt.json`: mathematics and symbolic notation.

The programming and mathematics corpus files are placeholders. Replace them with sufficiently large, curated, legally usable datasets before training. The trainer rejects corpora that are too small for the configured context.

## Train by profile

```bash
python -m dosllm.train --profile profiles/general_pt.json
python -m dosllm.train --profile profiles/code_pt.json
python -m dosllm.train --profile profiles/math_pt.json
```

A command-line option overrides its profile value, for example:

```bash
python -m dosllm.train --profile profiles/general_pt.json --steps 5000 --width 96
```

Export each checkpoint separately:

```bash
python -m dosllm.export --checkpoint artifacts/general-pt/checkpoint.pt --out artifacts/general-pt/int8
python -m dosllm.export --checkpoint artifacts/code-pt/checkpoint.pt --out artifacts/code-pt/int8
python -m dosllm.export --checkpoint artifacts/math-pt/checkpoint.pt --out artifacts/math-pt/int8
```

Generate with the selected model:

```bash
python -m dosllm.generate --checkpoint artifacts/general-pt/checkpoint.pt --prompt "Olá"
python -m dosllm.generate --checkpoint artifacts/code-pt/checkpoint.pt --prompt "Em Python, uma função"
```

## Design rules

1. Never mix specialist corpora by accident. Each model has an explicit data manifest.
2. Keep model IDs stable and checkpoint paths separate.
3. Compare each specialist against a general baseline on task-specific held-out examples.
4. A specialist is only useful if it beats the baseline on its intended task without unacceptable regressions.
5. Do not claim that a tiny model is a reliable calculator, programmer, or factual assistant without evaluation.
6. For a floppy release, distribute only the selected model(s) that fit the storage budget. Three separate models each under 1.44 MiB do not imply all three fit on one disk.
7. A shared runtime can load different model files; it does not require one executable per model.

## Future multi-model launcher

The DOS runtime will accept a model filename, e.g. `DOSLLM GENERAL.BIN` or `DOSLLM CODE.BIN`. A later menu/dispatcher can select a model by task. Initially, load one model at a time to keep RAM requirements low.
