# VLM Playground

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/code-MIT-22c55e.svg)](LICENSE)
[![Models: local](https://img.shields.io/badge/models-local%20only-7c3aed.svg)](#requirements-and-downloads)

A local, inspectable playground for open vision-language models: benchmark deterministic
image tasks, investigate photos with cited crop-and-zoom evidence, reconstruct videos as
timestamped storyboards, or narrate a live webcam with object detection.

![VLM Playground interface](docs/media/detective-lab-overview.jpg)

<p align="center"><em>The actual local Gradio interface running Qwen3.8-27B Q4—not a UI mockup. See <a href="docs/media/PROVENANCE.md">media provenance</a>.</em></p>

[Quick start](#quick-start) · [Modes](#what-you-can-run) · [Measured results](RESULTS.md) ·
[Documentation](#documentation) · [Contributing](CONTRIBUTING.md)

## Why this repository

- **Evidence stays visible.** Photo answers cite model-selected regions; video answers
  cite timestamped frames that the user can inspect.
- **One comparison path.** The same deterministic OCR, counting, and chart fixtures run
  through Transformers checkpoints or a quantized Ollama model.
- **Local by default.** Images, webcam frames, model requests, and reports remain on the
  machine unless the operator deliberately enables Gradio sharing.
- **Limits are explicit.** The video lab is frame-sampled multi-image reasoning, not
  native temporal encoding, and the three benchmark cases are smoke tests—not a model
  leaderboard.

## Project status

| Surface | Status | Tested path | Important limit |
| --- | --- | --- | --- |
| Visual Detective Lab | Ready | Qwen3.8-27B Q4 via Ollama | Video uses a labeled storyboard |
| Deterministic benchmark | Ready | Qwen3-VL, Gemma 4, Qwen3.8 | Three synthetic cases only |
| Webcam monitor | Experimental | Gemma 4 + RF-DETR Nano | Browser/WebRTC and GPU dependent |
| Native video encoding | Not implemented | — | Requires a video-aware runtime |
| 6D object pose | Design note only | — | See [tracked exploration](notes/2026-08-07-tracked-6d-object-pose-exploration.md) |

The current measurements were collected on Linux with an NVIDIA RTX PRO 5000 Blackwell
Laptop GPU (23.42 GiB). CPU execution and other operating systems are not part of the
tested support profile.

## Completed investigations

<p align="center">
  <a href="docs/media/detective-photo-complete.jpg"><img src="docs/media/detective-photo-complete.jpg" alt="Completed photo investigation with cited evidence" width="49%"></a>
  <a href="docs/media/detective-video-complete.jpg"><img src="docs/media/detective-video-complete.jpg" alt="Completed video timeline reconstruction" width="49%"></a>
</p>

<p align="center"><em>Click either capture for the full-size interface. These are completed local model runs captured from Chrome at commit <code>0512d84</code>.</em></p>

## Quick start

The shortest representative path launches the Visual Detective Lab with six bundled
photo and video examples.

Prerequisites: [uv](https://docs.astral.sh/uv/),
[Ollama](https://ollama.com/download), FFmpeg, and an NVIDIA GPU with about 20 GiB free
VRAM for the default model.

```bash
uv sync --extra webapp
ollama pull hf.co/ggml-org/Qwen3.8-27B-GGUF:Q4_K_M
uv run vlm-detective
```

Open `http://127.0.0.1:7861`, choose a bundled or uploaded file, and run an investigation.
Annotated images, timestamped storyboards, and JSON reports are written to
`artifacts/detective_lab/`.

The first setup is large: CUDA-enabled PyTorch dependencies and the Qwen3.8 Q4 model are
multi-gigabyte downloads. The verified model plus vision projector occupied 17.76 GiB of
VRAM with an 8K detective context. No Hugging Face token is required for the listed public
checkpoints.

### No-model CPU check

These commands verify that the package installs and the CLI runs without Ollama or a GPU.
They print runtime information and write the deterministic benchmark fixtures.

```bash
uv sync --group dev
uv run vlm-playground info
uv run vlm-playground fixtures --output-dir artifacts/fixtures
```

`info` reports CUDA availability and package versions. `fixtures` writes the OCR, counting,
and chart images used by the smoke tests to `artifacts/fixtures/`.

## What you can run

| Goal | Command | Backend |
| --- | --- | --- |
| Photo and video detective UI | `uv run vlm-detective` | Ollama |
| Latest-Qwen fixture smoke test | `uv run vlm-playground bench-ollama` | Ollama |
| Transformers fixture benchmark | `uv run vlm-playground bench` | Transformers |
| Ask about one image | `uv run vlm-playground ask IMAGE PROMPT` | Transformers |
| Two-pass photo investigation | `uv run vlm-playground investigate IMAGE QUESTION` | Ollama |
| Live webcam monitor | `uv run vlm-webcam --model gemma4-e2b` | Transformers + RF-DETR |

Run `uv run vlm-playground info` before a comparison to record CUDA availability,
GPU memory, and package versions. Models are loaded one at a time, and reports retain the
checkpoint identity, hardware metadata, timings, answers, and strict fixture checks.

## How the detective path works

```mermaid
flowchart LR
    A[Photo or video] --> B{Input type}
    B -->|Photo| C[Qwen selects up to 2 regions]
    C --> D[Crop + zoom evidence]
    D --> E[Answer citing R1 / R2]
    B -->|Video| F[FFmpeg samples frames]
    F --> G[Labeled timestamp storyboard]
    G --> H[Qwen event timeline citing F1…Fn]
    E --> I[Annotated image + JSON]
    H --> J[Storyboard + JSON]
```

The model never receives an unmarked claim of native video understanding: the exact
storyboard supplied to Qwen is displayed and saved beside its answer.

![Completed photo-evidence and video-timeline artifacts](docs/media/detective-demo.webp)

<p align="center"><em>The same completed runs as compact, inspectable output artifacts.</em></p>

## Requirements and downloads

| Profile | Practical hardware | Downloads on first use |
| --- | --- | --- |
| Qwen3.8-27B Q4 detective | NVIDIA GPU, ~20 GiB free VRAM recommended | GGUF model + vision projector |
| Qwen3-VL 2B / 4B benchmark | ~5 / ~10 GiB VRAM | Hugging Face checkpoint |
| Gemma 4 E2B / E4B | ~10 / ~15 GiB measured peak | Hugging Face checkpoint |
| Webcam detector | Additional GPU headroom | RF-DETR Nano, about 350 MB |

The project uses the official PyTorch CUDA 12.8 wheel index for NVIDIA Blackwell support.
Close unrelated GPU processes before comparing throughput. Full checkpoint identities and
local measurements are in [RESULTS.md](RESULTS.md).

## Documentation

- [Visual Detective Lab](docs/DETECTIVE_LAB.md) — examples, evidence flow, outputs, and
  video limitations.
- [Benchmarking guide](docs/BENCHMARKING.md) — model aliases, reproducible commands, and
  result interpretation.
- [Webcam monitor](docs/WEBCAM.md) — WebRTC startup, controls, downloads, and privacy.
- [Third-party notices](THIRD_PARTY_NOTICES.md) — model, dependency, and media license
  boundaries.
- [Release checklist](docs/RELEASING.md) — verification and maintainer-owned repository
  settings.

## Development

```bash
uv sync --extra webapp --group dev
uv run ruff check .
uv run pytest
uv build
```

The test suite uses deterministic fixtures and fake model/detector implementations where
possible; it does not download checkpoints or require a GPU. See
[CONTRIBUTING.md](CONTRIBUTING.md) for empirical-evidence expectations when changing
model behavior.

## License and attribution

Repository code is licensed under [MIT](LICENSE). That license does not relicense model
weights, datasets, downloaded dependencies, or third-party media. The bundled Creative
Commons samples retain their original licenses and attribution; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the
[asset manifest](src/vlm_playground/assets/detective/README.md).

Model downloads remain subject to their upstream model cards and licenses.
