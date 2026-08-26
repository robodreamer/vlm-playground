# Public media provenance

These assets are evidence derivatives, not conceptual mockups.

| Asset | Source | Commit/profile | State | Transform |
| --- | --- | --- | --- | --- |
| `detective-lab-overview.jpg` | Live Visual Detective Lab served locally and captured in Chrome on 2026-08-26 | `0512d84`; `hf.co/ggml-org/Qwen3.8-27B-GGUF:Q4_K_M`, Ollama, 8192-token context, thinking off | Ready, bundled workshop photo selected | Full-page browser capture at 945 px content width; no crop or retouching |
| `detective-photo-complete.jpg` | Live photo investigation captured in Chrome on 2026-08-26 | Same profile | Completed; finding cites regions R1 and R2 | Full-page browser capture at 945 px content width; no crop or retouching |
| `detective-video-complete.jpg` | Live video investigation captured in Chrome on 2026-08-26 | Same profile | Completed; timeline cites frames F2–F8 | Full-page browser capture at 945 px content width; no crop or retouching |
| `detective-demo.webp` | Photo run `20260826T175653Z` and video run `20260826T175707Z` | `cd506cf`; `hf.co/ggml-org/Qwen3.8-27B-GGUF:Q4_K_M`, Ollama, 8192-token context, thinking off | Completed | Photo resized beside a text summary; storyboard resized below; labels added |
| `social-card.png` | Photo run `20260826T175653Z` | Same profile | Completed | 1280×640 crop with project title and scope labels |
| `photo-report.json` | Photo run `20260826T175653Z` | Same profile | Completed | Removed the machine-local artifact path; inference values unchanged |
| `video-report.json` | Video run `20260826T175707Z` | Same profile | Completed | Removed the machine-local artifact path; inference values unchanged |

Source-output SHA-256 values:

```text
7d68d3077af24c69932c183b6006c15a405d86807ed9603fd111ba17ef6bfe1b  detective-lab-overview.jpg
f79dfd3577079a3471344849decfd304e91b938b3d1ebeb429d7dd1b0b2f3c1a  detective-photo-complete.jpg
bce00636f281e7e58c4b8c068cf4872f594f78df4e393873ea669a33ff48e5a5  detective-video-complete.jpg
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
