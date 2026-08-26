# Benchmarking guide

The benchmark generates the same deterministic OCR, object-counting, and bar-chart images
for every checkpoint. Exact checks are deliberately small and strict; the recorded model
answers are more important than the aggregate score.

## Transformers checkpoints

```bash
uv sync
uv run vlm-model-experiment info
uv run vlm-model-experiment bench
```

Available aliases:

| Alias | Checkpoint | Observed/planned memory |
| --- | --- | ---: |
| `qwen3-vl-2b` | `Qwen/Qwen3-VL-2B-Instruct` | ~4.3 GB BF16 |
| `qwen3-vl-4b` | `Qwen/Qwen3-VL-4B-Instruct` | ~8.9 GB BF16 |
| `qwen3-vl-8b` | `Qwen/Qwen3-VL-8B-Instruct` | ~17.5 GB BF16 |
| `gemma4-e2b` | `google/gemma-4-E2B-it` | 9.59 GiB measured peak |
| `gemma4-e4b` | `google/gemma-4-E4B-it` | 14.88 GiB measured peak |

Compare selected models or cases:

```bash
uv run vlm-model-experiment bench --models qwen3-vl-4b gemma4-e2b
uv run vlm-model-experiment bench --models gemma4-e2b --cases ocr
```

Checkpoint IDs compatible with Transformers' image-to-text auto classes may be passed in
place of an alias. `--dtype auto` chooses BF16 on compatible CUDA hardware and FP32 on CPU.

## Qwen3.8 through Ollama

The official BF16/FP8 27B checkpoint does not fit in 24 GB VRAM. The tested path uses
`ggml-org`'s Q4_K_M GGUF conversion plus its vision projector:

```bash
ollama pull hf.co/ggml-org/Qwen3.8-27B-GGUF:Q4_K_M
uv run vlm-model-experiment bench-ollama \
  --output artifacts/qwen3.8-27b-q4.json
```

The benchmark defaults to a 4096-token context to preserve GPU headroom. Use
`--context-tokens` only after checking resident memory.

## Reproducibility and interpretation

Runs use greedy decoding, temperature zero where supported, thinking disabled, and fixed
synthetic fixtures. Reports include hardware/package metadata, resolved checkpoint IDs,
load placement, raw answers, latency, throughput, and memory measurements.

Before a comparative run:

1. Close unrelated GPU workloads.
2. Run `uv run vlm-model-experiment info` and record free VRAM.
3. Use the same cases, generation limits, context, backend, and warm/cold-run policy.
4. Retain the JSON report rather than copying only the pass count.

The three fixture checks are regression smoke tests. They are not statistically meaningful
quality evaluations, paper reproductions, or evidence of general model superiority. See
[RESULTS.md](../RESULTS.md) for the machine's recorded runs and caveats.
