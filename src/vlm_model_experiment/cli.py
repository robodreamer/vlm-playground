from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch
import transformers

from .fixtures import create_cases
from .ollama_runner import LATEST_QWEN_OLLAMA_ALIAS, OllamaInferenceResult, OllamaVLMRunner
from .runner import MODEL_ALIASES, InferenceResult, VLMRunner, resolve_model
from .visual_detective import investigate


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run local vision-language model image tests")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("info", help="Show runtime and model information")

    fixtures = subparsers.add_parser("fixtures", help="Generate benchmark fixture images")
    fixtures.add_argument("--output-dir", type=Path, default=Path("artifacts/fixtures"))

    bench = subparsers.add_parser("bench", help="Benchmark one or more checkpoints")
    bench.add_argument("--models", nargs="+", default=["qwen3-vl-2b", "qwen3-vl-4b"])
    bench.add_argument(
        "--cases",
        nargs="+",
        choices=("ocr", "counting", "chart"),
        default=["ocr", "counting", "chart"],
    )
    _add_generation_options(bench)
    bench.add_argument("--output", type=Path)

    ollama_bench = subparsers.add_parser(
        "bench-ollama", help="Benchmark the latest quantized Qwen model through Ollama"
    )
    ollama_bench.add_argument("--model", default=LATEST_QWEN_OLLAMA_ALIAS)
    ollama_bench.add_argument(
        "--cases",
        nargs="+",
        choices=("ocr", "counting", "chart"),
        default=["ocr", "counting", "chart"],
    )
    ollama_bench.add_argument("--max-new-tokens", type=int, default=64)
    ollama_bench.add_argument("--context-tokens", type=int, default=4096)
    ollama_bench.add_argument("--host", default="http://127.0.0.1:11434")
    ollama_bench.add_argument("--output", type=Path)

    detective = subparsers.add_parser(
        "investigate", help="Use Qwen3.8 to select, zoom, and cite visual evidence"
    )
    detective.add_argument("image", type=Path)
    detective.add_argument("question")
    detective.add_argument("--model", default=LATEST_QWEN_OLLAMA_ALIAS)
    detective.add_argument("--context-tokens", type=int, default=4096)
    detective.add_argument("--host", default="http://127.0.0.1:11434")
    detective.add_argument("--output-dir", type=Path, default=Path("artifacts/investigations"))

    ask = subparsers.add_parser("ask", help="Ask a question about a local image")
    ask.add_argument("image", type=Path)
    ask.add_argument("prompt")
    ask.add_argument("--model", default="qwen3-vl-4b")
    _add_generation_options(ask)
    return parser


def _add_generation_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "float16", "float32"),
        default="auto",
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)


def _hardware_info() -> dict[str, object]:
    info: dict[str, object] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
    }
    if torch.cuda.is_available():
        free_memory, _ = torch.cuda.mem_get_info(0)
        info.update(
            {
                "gpu": torch.cuda.get_device_name(0),
                "gpu_memory_gib": round(
                    torch.cuda.get_device_properties(0).total_memory / (1024**3), 2
                ),
                "gpu_free_gib": round(free_memory / (1024**3), 2),
                "compute_capability": ".".join(
                    str(value) for value in torch.cuda.get_device_capability(0)
                ),
                "bf16_supported": torch.cuda.is_bf16_supported(),
            }
        )
    return info


def _print_info() -> None:
    print(json.dumps(_hardware_info(), indent=2))
    print("\nModel aliases:")
    alias_width = max(map(len, MODEL_ALIASES))
    for alias, model in MODEL_ALIASES.items():
        print(f"  {alias:>{alias_width}}  {model}")


def _print_result(result: InferenceResult) -> None:
    status = "PASS" if result.passed else "FAIL" if result.passed is False else "N/A"
    memory = f"{result.peak_cuda_gib:.2f} GiB" if result.peak_cuda_gib is not None else "CPU"
    print(
        f"[{status}] {result.case:<8} {result.elapsed_seconds:>6.2f}s  "
        f"{result.tokens_per_second:>6.1f} tok/s  peak {memory}"
    )
    print(f"  {result.response}")


def _print_ollama_result(result: OllamaInferenceResult) -> None:
    status = "PASS" if result.passed else "FAIL" if result.passed is False else "N/A"
    memory = (
        f"{result.resident_vram_gib:.2f} GiB" if result.resident_vram_gib is not None else "unknown"
    )
    print(
        f"[{status}] {result.case:<8} {result.elapsed_seconds:>6.2f}s  "
        f"{result.tokens_per_second:>6.1f} tok/s  resident {memory}"
    )
    print(f"  {result.response}")


def _run_bench(args: argparse.Namespace) -> int:
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    artifact_dir = Path("artifacts")
    cases = create_cases(artifact_dir / "fixtures")
    output = args.output or artifact_dir / f"benchmark-{run_id}.json"
    output.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    loads: list[dict[str, object]] = []
    report: dict[str, object] = {
        "run_id": run_id,
        "hardware": _hardware_info(),
        "models": [resolve_model(model) for model in args.models],
        "cases": args.cases,
        "loads": loads,
        "results": results,
        "errors": errors,
    }

    for requested_model in args.models:
        runner = VLMRunner(requested_model, args.dtype)
        print(f"\nLoading {runner.model_id} ...", flush=True)
        try:
            runner.load()
            placement = runner.device_placement()
            loads.append(
                {
                    "model": runner.model_id,
                    "load_seconds": runner.load_seconds,
                    "placement": placement,
                }
            )
            print(f"Loaded in {runner.load_seconds:.2f}s on {', '.join(placement)}")
            if "cpu" in placement and torch.cuda.is_available():
                print(
                    "Warning: part of the model was offloaded to CPU; check available VRAM "
                    "before comparing throughput.",
                    file=sys.stderr,
                )
            for case_name in args.cases:
                result = runner.run_case(cases[case_name], args.max_new_tokens)
                results.append(result.to_dict())
                _print_result(result)
        except Exception as exc:  # noqa: BLE001 - preserve failures and continue other models
            errors.append(
                {
                    "model": runner.model_id,
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
            )
            print(f"ERROR {runner.model_id}: {type(exc).__name__}: {exc}", file=sys.stderr)
        finally:
            runner.unload()
            output.write_text(json.dumps(report, indent=2) + "\n")

    passed = sum(result["passed"] is True for result in results)
    scored = sum(result["passed"] is not None for result in results)
    print(f"\nScore: {passed}/{scored} exact checks passed")
    print(f"Report: {output}")
    return 1 if errors else 0


def _run_ollama_bench(args: argparse.Namespace) -> int:
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    artifact_dir = Path("artifacts")
    cases = create_cases(artifact_dir / "fixtures")
    output = args.output or artifact_dir / f"benchmark-qwen3.8-{run_id}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    runner = OllamaVLMRunner(
        args.model,
        host=args.host,
        context_tokens=args.context_tokens,
    )
    runner.check_model()
    results: list[dict[str, object]] = []
    for case_name in args.cases:
        result = runner.run_case(cases[case_name], args.max_new_tokens)
        results.append(result.to_dict())
        _print_ollama_result(result)
    report = {
        "run_id": run_id,
        "backend": "ollama",
        "hardware": _hardware_info(),
        "model": runner.model_id,
        "results": results,
    }
    output.write_text(json.dumps(report, indent=2) + "\n")
    passed = sum(result["passed"] is True for result in results)
    scored = sum(result["passed"] is not None for result in results)
    print(f"\nScore: {passed}/{scored} exact checks passed")
    print(f"Report: {output}")
    return 0


def _run_investigation(args: argparse.Namespace) -> int:
    if not args.image.is_file():
        raise SystemExit(f"Image not found: {args.image}")
    runner = OllamaVLMRunner(
        args.model,
        host=args.host,
        context_tokens=args.context_tokens,
    )
    runner.check_model()
    result = investigate(runner, args.image, args.question, args.output_dir)
    print(result.answer)
    print("\nSelected evidence:")
    for index, region in enumerate(result.regions, start=1):
        print(f"  R{index} {region.label}: {region.reason} {list(region.box)}")
    print(f"\nAnnotated image: {result.annotated_image}")
    print(f"Planning {result.planning_seconds:.2f}s · answering {result.answering_seconds:.2f}s")
    return 0


def _run_ask(args: argparse.Namespace) -> int:
    if not args.image.is_file():
        raise SystemExit(f"Image not found: {args.image}")
    runner = VLMRunner(args.model, args.dtype)
    print(f"Loading {runner.model_id} ...", flush=True)
    try:
        runner.load()
        response, metrics = runner.generate(args.image, args.prompt, args.max_new_tokens)
        print(response)
        print(
            f"\n{metrics['elapsed_seconds']:.2f}s, {metrics['tokens_per_second']:.1f} tok/s",
            file=sys.stderr,
        )
    finally:
        runner.unload()
    return 0


def main() -> int:
    args = _parser().parse_args()
    if args.command == "info":
        _print_info()
        return 0
    if args.command == "fixtures":
        cases = create_cases(args.output_dir)
        for case in cases.values():
            print(case.image_path)
        return 0
    if args.command == "bench":
        return _run_bench(args)
    if args.command == "bench-ollama":
        return _run_ollama_bench(args)
    if args.command == "investigate":
        return _run_investigation(args)
    if args.command == "ask":
        return _run_ask(args)
    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
