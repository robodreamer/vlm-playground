# Public media provenance

These assets are evidence derivatives, not conceptual mockups.

| Asset | Source | Commit/profile | State | Transform |
| --- | --- | --- | --- | --- |
| `detective-demo.webp` | Photo run `20260826T175653Z` and video run `20260826T175707Z` | `cd506cf`; `hf.co/ggml-org/Qwen3.8-27B-GGUF:Q4_K_M`, Ollama, 8192-token context, thinking off | Completed | Photo resized beside a text summary; storyboard resized below; labels added |
| `social-card.png` | Photo run `20260826T175653Z` | Same profile | Completed | 1280×640 crop with project title and scope labels |
| `photo-report.json` | Photo run `20260826T175653Z` | Same profile | Completed | Removed the machine-local artifact path; inference values unchanged |
| `video-report.json` | Video run `20260826T175707Z` | Same profile | Completed | Removed the machine-local artifact path; inference values unchanged |

Source-output SHA-256 values:

```text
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

The current in-app browser was unavailable during the launch pass, so no UI screenshot is
published. The README labels these files as completed outputs rather than an interface
capture.
