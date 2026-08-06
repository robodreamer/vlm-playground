# Initial Results

Run on 2026-08-06 with:

- NVIDIA RTX PRO 5000 Blackwell Generation Laptop GPU (23.42 GiB)
- PyTorch 2.11.0 with CUDA 12.8
- Transformers 5.14.1
- bfloat16 weights, SDPA attention, greedy decoding

## Clean GPU comparison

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

Repeat the clean 8B run when `uv run qwen-vlm info` shows at least 20 GiB free:

```bash
uv run qwen-vlm bench --models 8b --output artifacts/comparison-8b-clean.json
```
