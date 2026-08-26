# Webcam monitor

The experimental webcam surface combines RF-DETR Nano boxes and dashboard metrics with a
selected Transformers VLM for periodic narration and manual questions.

## Launch

```bash
uv sync --extra webapp
uv run vlm-webcam --model gemma4-e2b
```

Open `http://127.0.0.1:7860`, click **Access Webcam**, grant camera permission, click
**Start live monitor**, and wait for **Camera ready** before asking a question. Browser
camera APIs require an initial user gesture.

## Behavior

- RF-DETR draws boxes and drives counts, a spatial heatmap, detector FPS, and an event log.
- Live narration runs on an adjustable interval and reports inference errors in the page.
- Manual questions use the retained latest frame and a multi-turn text history.
- Manual inference pauses live narration so the two requests never use the model
  concurrently.
- Switching the active model unloads the previous checkpoint before loading the next.
- The WebRTC path processes the latest frame and does not create a video recording.

On first detector use, RF-DETR downloads its Nano checkpoint (about 350 MB) to
`~/.roboflow/models/`. VLM weights use the Hugging Face cache. Both are lazy-loaded.

## Privacy and networking

Frames stay in the local browser/server path when bound to localhost. A non-localhost
camera page generally requires HTTPS. `--share` creates a public Gradio tunnel and should
only be used when that exposure is intentional. Do not use the webcam surface for
security, safety-critical monitoring, identity recognition, or unattended decision-making.

## Hardware notes

Gemma 4 E2B is the default practical profile for a 24 GB GPU. E4B leaves less headroom for
the detector. Only one VLM is kept resident, but actual usage varies with input resolution,
generation length, and runtime versions.
