# Public media provenance

These assets are evidence derivatives, not conceptual mockups.

| Asset | Source | Commit/profile | State | Transform |
| --- | --- | --- | --- | --- |
| `detective-lab-overview.jpg` | Live VLM Playground served locally and captured in Chrome on 2026-08-26 | `0512d84` base plus rename worktree; `hf.co/ggml-org/Qwen3.8-27B-GGUF:Q4_K_M`, Ollama, 8192-token context, thinking off | Ready, bundled workshop photo selected | Browser viewport capture at 1006×959; no crop or retouching |
| `detective-photo-complete.jpg` | Live photo investigation captured in Chrome on 2026-08-26 | Same profile | Completed; finding cites regions R1 and R2 | Full-page browser capture at 1378 px content width; no crop or retouching |
| `detective-video-complete.jpg` | Live video investigation captured in Chrome on 2026-08-26 | Same profile | Completed; timeline cites frames F2–F8 | Full-page browser capture at 1378 px content width; no crop or retouching |
| `detective-demo.webp` | Photo run `20260826T175653Z` and video run `20260826T175707Z` | `cd506cf`; `hf.co/ggml-org/Qwen3.8-27B-GGUF:Q4_K_M`, Ollama, 8192-token context, thinking off | Completed | Photo resized beside a text summary; storyboard resized below; labels added |
| `social-card.png` | Photo run `20260826T175653Z` | Same profile | Completed | 1280×640 crop with project title and scope labels |
| `photo-report.json` | Photo run `20260826T175653Z` | Same profile | Completed | Removed the machine-local artifact path; inference values unchanged |
| `video-report.json` | Video run `20260826T175707Z` | Same profile | Completed | Removed the machine-local artifact path; inference values unchanged |

Source-output SHA-256 values:

```text
13a35c346cd6bc9438664842e33414061c6806f9858c756c6c077e80ffa2a730  detective-lab-overview.jpg
016a09b8c0ef21bf0552d7a1b4ed770d4f21dba5ca0c30204dcef5cadcd9efb4  detective-photo-complete.jpg
03650d227377b3ec8a4e0e74962b32b59ed6f0552dd4f250d639c3365abba689  detective-video-complete.jpg
f0dbc91e4e88e69a6f774b763df8663a76473a159ab55df6cb25f6213b3f4369  social-card.png
53e953740fa41c7b7bd5e686fed4fd17e7d9e592db2bc82fe4fb45fd55ad7b01  annotated photo PNG
1fe2a6b739e8141a9d20032057e0968635c71a1c162d238f21053f7bb8a67984  timeline storyboard JPEG
```

The source inputs are the original project assets `workshop_mystery.png` and
`studio_security.mp4`. Generate the public derivatives with:

```bash
uv run python tools/generate_public_media.py \
  --photo artifacts/detective_lab/smoke/photos/investigation-20260826T175653Z.png \
  --timeline artifacts/detective_lab/smoke/videos/timeline-20260826T175707Z.jpg
```

The three UI captures show the actual Gradio application in Chrome. The overview was
captured after the bundled workshop scene loaded; the completed captures were taken only
after the corresponding model request finished and the evidence image or storyboard was
visible. Browser chrome, desktop content, and machine-local paths are not present.
