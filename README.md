# Qwen VLM Lab

A compact local test bench for the official Qwen3-VL Instruct checkpoints. It compares
model answers, generation latency, throughput, and peak CUDA memory on deterministic
image tasks.

See [RESULTS.md](RESULTS.md) for the initial measurements on this machine.

Qwen3-VL is Qwen's current dedicated vision-language family. This lab uses the Instruct
variants for concise, deterministic evaluation; checkpoint IDs for compatible Thinking
variants can also be passed directly.

The default comparison uses:

| Alias | Checkpoint | BF16 weight size (approx.) | Suggested use |
| --- | --- | ---: | --- |
| `2b` | `Qwen/Qwen3-VL-2B-Instruct` | 4.3 GB | Fast smoke tests |
| `4b` | `Qwen/Qwen3-VL-4B-Instruct` | 8.9 GB | Quality/speed middle ground |
| `8b` | `Qwen/Qwen3-VL-8B-Instruct` | 17.5 GB | Highest-quality dense model that fits a 24 GB GPU |

Models are loaded one at a time. Downloads are cached by Hugging Face outside this repo.

## Setup

This project uses the official PyTorch CUDA 12.8 wheel index, which supports NVIDIA
Blackwell GPUs.

```bash
uv sync
uv run qwen-vlm info
```

No Hugging Face token is required for these public checkpoints.

## Run the benchmark

Run all three synthetic tasks against the two smaller checkpoints:

```bash
uv run qwen-vlm bench --models 2b 4b
```

Add the 8B model when you want the full local comparison:

```bash
uv run qwen-vlm bench --models 2b 4b 8b
```

Limit a quick smoke run to one model and one task:

```bash
uv run qwen-vlm bench --models 2b --cases ocr
```

Each run writes its fixtures and a timestamped JSON report under `artifacts/`. The
terminal output includes a lightweight exact-answer score; inspect the recorded answers
for qualitative comparison as well.

## Ask about your own image

```bash
uv run qwen-vlm ask ./photo.jpg "Describe the image and transcribe any visible text." --model 4b
```

Checkpoint IDs may be used in place of aliases:

```bash
uv run qwen-vlm ask ./diagram.png "Explain this diagram." \
  --model Qwen/Qwen3-VL-8B-Instruct
```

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
