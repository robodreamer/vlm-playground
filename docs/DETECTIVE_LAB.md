# Visual Detective Lab

The Visual Detective Lab is the fastest way to understand this repository. It packages
two inspectable reasoning patterns behind one local Gradio interface.

## Launch

```bash
uv sync --extra webapp
ollama pull hf.co/ggml-org/Qwen3.8-27B-GGUF:Q4_K_M
uv run vlm-detective
```

Open `http://127.0.0.1:7861`. Use `--host`, `--port`, `--ollama-host`, or
`--context-tokens` to change the defaults. `--share` creates a public Gradio tunnel; do
not enable it for sensitive media.

## Photo detective

The first pass asks Qwen to return up to two normalized evidence boxes without answering
the question. The lab draws those boxes, crops them, and sends the full scene plus zoomed
regions to a second pass. The final answer cites `[R1]` and `[R2]` when regions are
available.

CLI equivalent:

```bash
uv run vlm-model-experiment investigate ./photo.jpg \
  "What detail best explains what is happening here?"
```

## Video timeline

FFmpeg extracts evenly spaced frames and arranges them into one timestamped storyboard.
Qwen receives that storyboard and returns a chronological JSON event list citing frame
labels such as `F3-F5`. The UI displays the exact storyboard, making skipped motion and
sampling ambiguity visible.

This is multi-image reasoning over sampled frames. It does not use native video tokens,
audio, optical flow, or Qwen temporal position encoding. Short events between samples can
be missed. Increasing the sample count improves coverage but also reduces each tile's
effective detail.

## Bundled examples and outputs

The lab includes three photos and three videos: two original mysteries and four normalized
Creative Commons samples. Full source, creator, license, checksum, and transformation
details are in the [asset manifest](../src/vlm_model_experiment/assets/detective/README.md).

Each run writes durable files under:

```text
artifacts/detective_lab/
├── photos/
│   ├── investigation-<timestamp>.png
│   └── investigation-<timestamp>.json
└── videos/
    ├── timeline-<timestamp>.jpg
    └── timeline-<timestamp>.json
```

The JSON is the machine-readable record. The PNG/JPEG is the visual evidence supplied or
selected during the run.

## Trust boundary

The crop tool only selects and transforms image pixels. It does not execute model-written
code, browse the web, alter source media, or call arbitrary tools. Ollama requests go to
the configured local host by default.
