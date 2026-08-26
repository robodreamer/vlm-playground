from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass

from .fixtures import BenchmarkCase
from .runner import score_response

LATEST_QWEN_OLLAMA_ALIAS = "qwen3.8-27b-q4"
OLLAMA_MODEL_ALIASES = {
    LATEST_QWEN_OLLAMA_ALIAS: "hf.co/ggml-org/Qwen3.8-27B-GGUF:Q4_K_M",
}


@dataclass(frozen=True)
class OllamaInferenceResult:
    model: str
    case: str
    response: str
    passed: bool | None
    elapsed_seconds: float
    load_seconds: float
    prompt_eval_seconds: float
    generated_tokens: int
    tokens_per_second: float
    resident_vram_gib: float | None
    quantization: str
    context_tokens: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def resolve_ollama_model(model: str) -> str:
    return OLLAMA_MODEL_ALIASES.get(model.casefold(), model)


class OllamaVLMRunner:
    def __init__(
        self,
        model: str = LATEST_QWEN_OLLAMA_ALIAS,
        *,
        host: str = "http://127.0.0.1:11434",
        context_tokens: int = 4096,
    ) -> None:
        self.model_id = resolve_ollama_model(model)
        self.host = host.rstrip("/")
        self.context_tokens = context_tokens

    def _request(self, path: str, payload: dict[str, object] | None = None) -> dict[str, object]:
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(
            f"{self.host}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                result: dict[str, object] = json.load(response)
                return result
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            raise RuntimeError(f"Ollama request failed ({exc.code}): {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Cannot reach Ollama at {self.host}: {exc.reason}") from exc

    def check_model(self) -> None:
        try:
            self._request("/api/show", {"model": self.model_id})
        except RuntimeError as exc:
            raise RuntimeError(
                f"Ollama model is unavailable. Run: ollama pull {self.model_id}"
            ) from exc

    def resident_vram_gib(self) -> float | None:
        response = self._request("/api/ps")
        models = response.get("models")
        if not isinstance(models, list):
            return None
        for model in models:
            if isinstance(model, dict) and model.get("name") == self.model_id:
                size_vram = model.get("size_vram")
                if isinstance(size_vram, int | float):
                    return float(size_vram) / (1024**3)
        return None

    def run_case(self, case: BenchmarkCase, max_new_tokens: int) -> OllamaInferenceResult:
        image = base64.b64encode(case.image_path.read_bytes()).decode()
        payload: dict[str, object] = {
            "model": self.model_id,
            "messages": [
                {
                    "role": "user",
                    "content": case.prompt,
                    "images": [image],
                }
            ],
            "stream": False,
            "think": False,
            "keep_alive": "5m",
            "options": {
                "temperature": 0,
                "seed": 0,
                "num_predict": max_new_tokens,
                "num_ctx": self.context_tokens,
            },
        }
        started = time.perf_counter()
        response = self._request("/api/chat", payload)
        elapsed = time.perf_counter() - started
        message = response.get("message")
        answer = message.get("content", "") if isinstance(message, dict) else ""
        answer = str(answer).strip()
        generated_tokens = int(response.get("eval_count", 0))
        eval_seconds = float(response.get("eval_duration", 0)) / 1e9
        return OllamaInferenceResult(
            model=self.model_id,
            case=case.name,
            response=answer,
            passed=score_response(case, answer),
            elapsed_seconds=elapsed,
            load_seconds=float(response.get("load_duration", 0)) / 1e9,
            prompt_eval_seconds=float(response.get("prompt_eval_duration", 0)) / 1e9,
            generated_tokens=generated_tokens,
            tokens_per_second=generated_tokens / eval_seconds if eval_seconds else 0.0,
            resident_vram_gib=self.resident_vram_gib(),
            quantization="Q4_K_M",
            context_tokens=self.context_tokens,
        )
