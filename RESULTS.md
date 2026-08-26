# Results

Test system:

- NVIDIA RTX PRO 5000 Blackwell Generation Laptop GPU (23.42 GiB)
- PyTorch 2.11.0 with CUDA 12.8
- Transformers 5.14.1
- bfloat16 weights, SDPA attention, greedy decoding

## Latest Qwen3.8 local test

Run on 2026-08-26. Qwen3.8-27B was released on 2026-08-14 and is Qwen's latest
open-weight vision-language model. The full official checkpoint is too large for this
GPU, so this test used `ggml-org/Qwen3.8-27B-GGUF` at Q4_K_M through Ollama 0.32.5 with
a 4096-token context and thinking disabled.

| Model | Task | Exact check | Warm latency | Throughput | Resident VRAM |
| --- | --- | --- | ---: | ---: | ---: |
| Qwen3.8-27B Q4_K_M | OCR | Pass | 1.60 s | 28.3 tok/s | 17.76 GiB |
| Qwen3.8-27B Q4_K_M | Counting | Pass | 1.11 s | 46.9 tok/s | 17.76 GiB |
| Qwen3.8-27B Q4_K_M | Chart | Pass | 1.34 s | 29.0 tok/s | 17.76 GiB |

It passed all three strict checks. Its OCR answer was exactly
`QWEN-314 $42.75 PAID`, correcting the invoice failure seen in the older Qwen3-VL
checkpoints. The initial cold request took 15.7 seconds, including a 10.7-second model
load; the table reports the subsequent warm run.

Reproduce it with:

```bash
uv run vlm-model-experiment bench-ollama \
  --output artifacts/qwen3.8-27b-q4.json
```

### Visual detective smoke test

The two-pass crop-and-zoom example was tested on the chart fixture with the question
“Which category has the tallest bar, and what is its value?” Qwen selected one tight
region around BETA and a second comparison region around ALPHA/GAMMA. The final answer
correctly returned `BETA, 50` and cited both regions. Planning took 15.99 seconds and the
evidence-grounded answer took 4.42 seconds.

## Gemma 4 comparison

Run on 2026-08-07 with a clean GPU. Both models were placed entirely on `cuda:0` and
passed all six strict checks.

| Model | Task | Exact check | Latency | Throughput | Peak CUDA |
| --- | --- | --- | ---: | ---: | ---: |
| Gemma 4 E2B IT | OCR | Pass | 0.97 s | 23.6 tok/s | 9.59 GiB |
| Gemma 4 E2B IT | Counting | Pass | 0.08 s | 25.3 tok/s | 9.59 GiB |
| Gemma 4 E2B IT | Chart | Pass | 0.40 s | 50.1 tok/s | 9.59 GiB |
| Gemma 4 E4B IT | OCR | Pass | 0.47 s | 36.3 tok/s | 14.88 GiB |
| Gemma 4 E4B IT | Counting | Pass | 0.12 s | 17.0 tok/s | 14.88 GiB |
| Gemma 4 E4B IT | Chart | Pass | 0.41 s | 26.7 tok/s | 14.88 GiB |

The complete prompts, generated answers, hardware metadata, and unrounded measurements
are in `artifacts/gemma4-e2b-e4b.json` after running:

```bash
uv run vlm-model-experiment bench --models gemma4-e2b gemma4-e4b \
  --output artifacts/gemma4-e2b-e4b.json
```

## Initial Qwen clean GPU comparison

Run on 2026-08-06 with a clean GPU.

| Model | Task | Exact check | Latency | Throughput | Peak CUDA |
| --- | --- | --- | ---: | ---: | ---: |
| Qwen3-VL-2B-Instruct | OCR | Fail | 0.82 s | 25.5 tok/s | 4.08 GiB |
| Qwen3-VL-2B-Instruct | Counting | Fail | 0.08 s | 24.2 tok/s | 4.06 GiB |
| Qwen3-VL-2B-Instruct | Chart | Fail | 0.11 s | 52.3 tok/s | 4.08 GiB |
| Qwen3-VL-4B-Instruct | OCR | Fail | 0.47 s | 44.4 tok/s | 8.43 GiB |
| Qwen3-VL-4B-Instruct | Counting | Pass | 0.09 s | 21.4 tok/s | 8.38 GiB |
| Qwen3-VL-4B-Instruct | Chart | Pass | 0.23 s | 25.6 tok/s | 8.43 GiB |

The exact checks are intentionally strict. The 2B model missed all three. The 4B model
correctly counted three red squares and read the highest chart bar as `Beta, 50`, but
misread the invoice total `$42.75` as `$47.50`.

These three synthetic examples are smoke tests, not a statistically meaningful model
evaluation. The generated answers in the JSON reports are the primary evidence; the
pass/fail column is a convenience.

## 8B placement caveat

An 8B run completed, but an unrelated Ollama `gpt-oss:20b` process was using 13.4 GB of
VRAM. Transformers therefore placed the 8B checkpoint across CUDA and CPU. Its observed
0.8–1.1 tok/s throughput and 8.9 GiB CUDA peak are not comparable with the clean runs
above.

Repeat the clean 8B run when `uv run vlm-model-experiment info` shows at least 20 GiB free:

```bash
uv run vlm-model-experiment bench --models qwen3-vl-8b \
  --output artifacts/comparison-8b-clean.json
```
