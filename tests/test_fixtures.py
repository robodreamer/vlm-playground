from pathlib import Path

from PIL import Image

from vlm_model_experiment.fixtures import BenchmarkCase, create_cases
from vlm_model_experiment.ollama_runner import resolve_ollama_model
from vlm_model_experiment.runner import resolve_model, score_response


def test_create_cases(tmp_path: Path) -> None:
    cases = create_cases(tmp_path)

    assert set(cases) == {"ocr", "counting", "chart"}
    for case in cases.values():
        assert case.image_path.is_file()
        with Image.open(case.image_path) as image:
            assert image.mode == "RGB"
            assert image.width >= 700


def test_score_expected_terms() -> None:
    case = BenchmarkCase(
        name="ocr",
        prompt="",
        image_path=Path("unused.png"),
        expected_terms=("qwen-314", "42.75", "paid"),
    )

    assert score_response(case, "QWEN-314 | $42.75 | PAID") is True
    assert score_response(case, "QWEN-314 | $42.75") is False


def test_score_expected_number_uses_first_standalone_integer() -> None:
    case = BenchmarkCase(
        name="counting",
        prompt="",
        image_path=Path("unused.png"),
        expected_number=3,
    )

    assert score_response(case, "3") is True
    assert score_response(case, "There are 3 red squares.") is True
    assert score_response(case, "I see 2 red squares and 3 shapes elsewhere.") is False


def test_resolve_model_alias_or_passthrough() -> None:
    assert resolve_model("qwen3-vl-4b") == "Qwen/Qwen3-VL-4B-Instruct"
    assert resolve_model("4B") == "Qwen/Qwen3-VL-4B-Instruct"
    assert resolve_model("gemma4-e2b") == "google/gemma-4-E2B-it"
    assert resolve_model("GEMMA4-E4B") == "google/gemma-4-E4B-it"
    assert resolve_model("some/model") == "some/model"


def test_resolve_ollama_model_alias_or_passthrough() -> None:
    assert resolve_ollama_model("QWEN3.8-27B-Q4") == ("hf.co/ggml-org/Qwen3.8-27B-GGUF:Q4_K_M")
    assert resolve_ollama_model("custom:model") == "custom:model"
