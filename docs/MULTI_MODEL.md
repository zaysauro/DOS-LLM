# Multi-model architecture

## One engine, many model artifacts

The repository is the shared factory and runtime. A model is an independently trained artifact, not a fork of the source code. The runtime loads one selected artifact at a time:

`DOSLLM.EXE GENERAL.BIN`
`DOSLLM.EXE CODE.BIN`
`DOSLLM.EXE MATH.BIN`

This keeps the executable and numerical kernels shared while allowing each model to specialize through its own training corpus and checkpoint.

## Suggested specialist portfolio

| Model ID | Intended task | Corpus |
|---|---|---|
| general-pt | Portuguese continuation and basic dialogue | general Portuguese |
| code-pt | programming concepts and code patterns | programming corpus |
| math-pt | mathematical language and worked examples | math corpus |
| dos-help | DOS commands, hardware, and troubleshooting | DOS manuals with compatible licenses |
| tiny-faq | narrow offline FAQ for a fixed product or organization | curated approved FAQ |

## Model isolation

Each model must have:
- unique ID and semantic version;
- architecture/config metadata;
- training dataset manifest and provenance;
- checkpoint and quantized export;
- evaluation set and benchmark results;
- measured disk footprint and peak RAM;
- compatibility declaration for runtime format.

Never silently overwrite a model with a different task. Store outputs in separate directories and publish immutable release artifacts.

## Combining models

The first implementation uses explicit selection, not an ensemble. An ensemble or router costs extra RAM and CPU and is not a sensible initial DOS target. A dispatcher may select a model from a keyword/menu while loading only that model into memory.

## Important limitation

Specialization does not magically create reasoning ability. A small model trained on narrow data becomes better at imitating patterns in that domain. Arithmetic correctness, executable code quality, and factual reliability require explicit tests and often deterministic tools outside the model.
