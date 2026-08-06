from __future__ import annotations

import gc
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from .fixtures import BenchmarkCase

if TYPE_CHECKING:
    from transformers import PreTrainedModel, ProcessorMixin


MODEL_ALIASES = {
    "2b": "Qwen/Qwen3-VL-2B-Instruct",
    "4b": "Qwen/Qwen3-VL-4B-Instruct",
    "8b": "Qwen/Qwen3-VL-8B-Instruct",
}


@dataclass(frozen=True)
class InferenceResult:
    model: str
    case: str
    response: str
    passed: bool | None
    elapsed_seconds: float
    generated_tokens: int
    tokens_per_second: float
    peak_cuda_gib: float | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def resolve_model(model: str) -> str:
    return MODEL_ALIASES.get(model.lower(), model)


def resolve_dtype(name: str) -> torch.dtype:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def score_response(case: BenchmarkCase, response: str) -> bool | None:
    normalized = response.casefold()
    if case.expected_number is not None:
        numbers = re.findall(r"(?<![\w.])-?\d+(?![\w.])", normalized)
        return bool(numbers) and int(numbers[0]) == case.expected_number
    if case.expected_terms:
        return all(term.casefold() in normalized for term in case.expected_terms)
    return None


class QwenRunner:
    def __init__(self, model_id: str, dtype_name: str = "auto") -> None:
        self.model_id = resolve_model(model_id)
        self.dtype = resolve_dtype(dtype_name)
        self.processor: ProcessorMixin | None = None
        self.model: PreTrainedModel | None = None
        self.load_seconds = 0.0

    def load(self) -> None:
        started = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            dtype=self.dtype,
            device_map="auto",
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        ).eval()
        self.load_seconds = time.perf_counter() - started

    def device_placement(self) -> list[str]:
        if self.model is None:
            return []
        device_map = getattr(self.model, "hf_device_map", None)
        if isinstance(device_map, dict):
            return sorted({str(device) for device in device_map.values()})
        return [str(self.model.device)]

    def generate(
        self, image_path: Path, prompt: str, max_new_tokens: int
    ) -> tuple[str, dict[str, float | int | None]]:
        if self.model is None or self.processor is None:
            raise RuntimeError("Load the model before generating")

        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs.pop("token_type_ids", None)
        inputs = inputs.to(self.model.device)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started

        input_tokens = inputs["input_ids"].shape[-1]
        generated = output_ids[:, input_tokens:]
        generated_tokens = generated.shape[-1]
        response = self.processor.batch_decode(
            generated,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()
        peak_cuda_gib = None
        if torch.cuda.is_available():
            peak_cuda_gib = torch.cuda.max_memory_allocated() / (1024**3)
        metrics: dict[str, float | int | None] = {
            "elapsed_seconds": elapsed,
            "generated_tokens": generated_tokens,
            "tokens_per_second": generated_tokens / elapsed if elapsed else 0.0,
            "peak_cuda_gib": peak_cuda_gib,
        }
        return response, metrics

    def run_case(self, case: BenchmarkCase, max_new_tokens: int) -> InferenceResult:
        response, metrics = self.generate(case.image_path, case.prompt, max_new_tokens)
        return InferenceResult(
            model=self.model_id,
            case=case.name,
            response=response,
            passed=score_response(case, response),
            elapsed_seconds=float(metrics["elapsed_seconds"]),
            generated_tokens=int(metrics["generated_tokens"]),
            tokens_per_second=float(metrics["tokens_per_second"]),
            peak_cuda_gib=(
                float(metrics["peak_cuda_gib"]) if metrics["peak_cuda_gib"] is not None else None
            ),
        )

    def unload(self) -> None:
        self.model = None
        self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
