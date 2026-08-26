# VLM Model Experiment

A compact local test bench for open vision-language models. It compares model answers,
generation latency, throughput, and peak CUDA memory on deterministic image tasks.

See [RESULTS.md](RESULTS.md) for measurements on this machine.

The built-in examples cover Qwen3-VL Instruct, Gemma 4 instruction-tuned checkpoints,
and the latest Qwen3.8 vision model through Ollama. Checkpoint IDs for other models
compatible with Transformers' image-to-text auto classes can also be passed directly.
Thinking is disabled so the short, greedy benchmark runs stay deterministic and score
only final answers.

Available aliases:

| Alias | Checkpoint | BF16 memory (approx.) | Suggested use |
| --- | --- | ---: | --- |
| `qwen3-vl-2b` | `Qwen/Qwen3-VL-2B-Instruct` | 4.3 GB | Fast Qwen smoke tests |
| `qwen3-vl-4b` | `Qwen/Qwen3-VL-4B-Instruct` | 8.9 GB | Qwen quality/speed middle ground |
| `qwen3-vl-8b` | `Qwen/Qwen3-VL-8B-Instruct` | 17.5 GB | Largest listed Qwen model for a 24 GB GPU |
| `gemma4-e2b` | `google/gemma-4-E2B-it` | 11.4 GB | Smaller Gemma 4 comparison |
| `gemma4-e4b` | `google/gemma-4-E4B-it` | 17.9 GB | Stronger Gemma 4 model for a 24 GB GPU |

[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) is newer than the models above,
but its official BF16 and FP8 checkpoints do not fit in 24 GB VRAM. The separate Ollama
path uses [`ggml-org`'s Q4_K_M conversion](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF)
of the official weights: about 19 GB for the model plus vision projector at runtime.

Models are loaded one at a time. Downloads are cached by Hugging Face outside this repo.
The Gemma figures are Google's BF16 inference-planning estimates, including 20% loading
overhead; actual peak memory depends on the prompt and runtime.

## Setup

This project uses the official PyTorch CUDA 12.8 wheel index, which supports NVIDIA
Blackwell GPUs.

```bash
uv sync
uv run vlm-model-experiment info
```

No Hugging Face token is required for these public checkpoints.

## Run the benchmark

Run all three synthetic tasks against the default Qwen checkpoints:

```bash
uv run vlm-model-experiment bench
```

Compare both Gemma 4 sizes:

```bash
uv run vlm-model-experiment bench --models gemma4-e2b gemma4-e4b
```

Run a cross-family comparison:

```bash
uv run vlm-model-experiment bench --models qwen3-vl-4b gemma4-e2b
```

### Run the latest Qwen3.8 model

Install Ollama, pull the model and vision projector once, then run the same fixtures:

```bash
ollama pull hf.co/ggml-org/Qwen3.8-27B-GGUF:Q4_K_M
uv run vlm-model-experiment bench-ollama
```

The command uses a 4K context by default so the quantized 27B model remains fully on a
24 GB GPU. Override it with `--context-tokens` when more memory is available. It reports
Ollama's resident VRAM rather than PyTorch's peak allocation.

### Visual detective: automatic crop-and-zoom

Ask Qwen3.8 to investigate an image rather than merely caption it:

```bash
uv run vlm-model-experiment investigate ./photo.jpg \
  "What detail best explains what is happening here?"
```

The first model pass selects up to two evidence regions using normalized coordinates.
The lab draws those boxes, crops the regions, and supplies the full image plus zoomed
crops to a second pass. The final answer cites `[R1]` and `[R2]`, while the annotated PNG
and a JSON report are saved under `artifacts/investigations/`.

This pattern is inspired by Qwen's official
[vision tool-calling demo](https://github.com/QwenLM/Qwen-Agent), which includes zoom-in
and image-search tools, and by llama.cpp's
[multimodal server](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md).
The local version deliberately exposes only the safe crop tool; it does not execute code
or browse the web.

### Visual Detective Lab UI

For a more playful version with ready-to-run media, launch the dedicated Gradio lab:

```bash
uv sync --extra webapp
uv run vlm-detective
```

Open `http://127.0.0.1:7861`. The **Photo detective** includes an original workshop
mystery plus real workshop and market photography, and shows Qwen's chosen crop regions
beside its cited finding. The **Video timeline** includes an illustrated security-camera
scene plus real cat and street-traffic clips, extracts evenly spaced frames, labels them
with timestamps, and asks Qwen to produce a structured event timeline. Both tabs accept
your own uploads, and their annotated images, storyboards, and JSON reports are saved
under `artifacts/detective_lab/`. Source and license details live beside the
[bundled media](src/vlm_model_experiment/assets/detective/README.md).

The bundled clip deliberately uses a frame storyboard instead of claiming native video
understanding. It works with stock Ollama and keeps the full timeline visible to the user;
true temporal encoding would require a video-aware runtime.

Limit a quick smoke run to one model and one task:

```bash
uv run vlm-model-experiment bench --models gemma4-e2b --cases ocr
```

Each run writes its fixtures and a timestamped JSON report under `artifacts/`. The
terminal output includes a lightweight exact-answer score; inspect the recorded answers
for qualitative comparison as well.

## Ask about your own image

```bash
uv run vlm-model-experiment ask ./photo.jpg \
  "Describe the image and transcribe any visible text." --model gemma4-e2b
```

Checkpoint IDs may be used in place of aliases:

```bash
uv run vlm-model-experiment ask ./diagram.png "Explain this diagram." \
  --model Qwen/Qwen3-VL-8B-Instruct
```

The previous `qwen-vlm` command and short `2b`, `4b`, and `8b` aliases remain available
for compatibility.

## Interactive webcam app

Install the optional web UI and launch Gemma 4 E2B:

```bash
uv sync --extra webapp
uv run vlm-webcam --model gemma4-e2b
```

To try the next size up on a 24 GB GPU:

```bash
uv run vlm-webcam --model gemma4-e4b
```

The app opens `http://127.0.0.1:7860`. Click **Access Webcam**, allow browser camera access,
then click **Start live monitor** and wait for **Camera ready** before using Ask. The
WebRTC path processes the newest live frame and returns an annotated frame; it does not
create or retain a video recording. Browsers require the initial user gesture, so the page
cannot start the webcam automatically. Its model picker lists every built-in alias and
accepts compatible Hugging Face checkpoint IDs. Loading a new selection unloads the old
model first so only one checkpoint occupies GPU memory. The same app capabilities remain
available for whichever model is selected. The initial model loads on the first VLM
question; changing the dropdown loads the new selection immediately.

- RF-DETR Nano draws real-time object boxes and drives the object counts, spatial heatmap,
  detector FPS, and event log.
- The selected VLM periodically narrates the scene in a dedicated panel below the camera;
  its enable checkbox lives in that panel, the video remains unobstructed, and the
  instruction and interval are adjustable. The panel reports startup and inference errors
  directly instead of failing silently.
- Change the **Active VLM** dropdown while the camera is live to unload the old checkpoint
  and load the new one without interrupting the WebRTC detector stream.
- Three questions are randomly sampled from a built-in scene-analysis pool. Click a
  suggestion to ask it immediately on the latest frame, or resample the buttons.
- Ask questions about the retained current webcam frame in a multi-turn visual
  conversation. The app waits for a valid frame and reports camera readiness in the UI
  instead of raising a server exception.
- Manual answers appear only in the question conversation. If live narration is enabled,
  it pauses while a manual question uses the model and resumes afterward; the two requests
  never run through the model at the same time.

It also includes OCR, object counting, spatial reasoning, and hazard-inspection prompts,
plus thinking, token-limit, latency, throughput, and peak-VRAM controls/readouts. Webcam
frames stay in the local browser/server path by default. If you bind to a non-localhost
address, browsers generally require HTTPS for camera access; `--share` supplies a public
Gradio tunnel, so use it only when that exposure is intentional.

On the first detector-enabled frame, RF-DETR downloads its Nano checkpoint (about 350 MB)
to `~/.roboflow/models/`; later launches use the cached copy. VLM weights use the Hugging
Face cache. The detector and VLM are both lazy-loaded, and only the selected VLM is kept
in memory.

The screenshot-inspired `@measure_plan` demo was publicly described as RF-DETR plus Gemma
4 running through Transformers.js, but I could not find its application source in the
creator's public repositories. This implementation reproduces the useful interaction
locally in Python. Two related open-source building blocks are
[Roboflow RF-DETR](https://github.com/roboflow/rf-detr) and NVIDIA's more general
[Live VLM WebUI](https://github.com/nvidia-ai-iot/live-vlm-webui).

## Useful options

```text
--dtype auto|bfloat16|float16|float32
--max-new-tokens N
--output PATH
```

`auto` selects bfloat16 on a compatible CUDA GPU and float32 on CPU. The benchmark uses
deterministic greedy decoding and the built-in PyTorch SDPA attention implementation,
so it does not require FlashAttention.

The `info` command reports free as well as total VRAM. Close or unload unrelated GPU
models before comparing throughput; Transformers may otherwise offload layers to CPU.
For a clean 8B bfloat16 run on a 24 GB GPU, aim for at least 20 GB free.

## Development checks

```bash
uv run ruff check .
uv run pytest
```

The repository code is MIT licensed. Model weights retain their upstream licenses.

## More playground directions

- **Native video timeline detective:** the included UI uses a transparent contact-sheet
  approach. True temporal encoding currently needs extra runtime work such as the
  community [`llama-video`](https://github.com/Cobdog/llama-video) patch.
- **Screenshot-to-prototype loop:** have Qwen produce HTML from a UI screenshot, render it
  locally, then ask the model to compare the render against the reference. This needs a
  sandboxed preview boundary before enabling generated code execution.
- **ComfyUI visual prompt critic:** pass images through Qwen3.8 to produce captions,
  prompt rewrites, and structured quality checks, similar to community
  [multimodal LLM nodes](https://github.com/KingManiya/ComfyUI-LLM-text-processor).
- **Voice-and-vision field notebook:** pair the camera workflow with a small Qwen Omni or
  Qwen ASR checkpoint. It is feasible, but two simultaneous models require deliberate
  VRAM scheduling on this GPU.
