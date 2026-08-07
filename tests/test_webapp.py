from __future__ import annotations

from typing import Any

import pytest
from PIL import Image

from vlm_model_experiment import webapp
from vlm_model_experiment.detector import Detection, DetectorResult
from vlm_model_experiment.webapp import (
    SUGGESTED_QUESTIONS,
    WebcamSession,
    guard_closed_ice_transport,
    sample_suggested_questions,
)


class FakeRunner:
    def __init__(self, model_id: str = "example/model", dtype_name: str = "auto") -> None:
        self.model_id = model_id
        self.dtype_name = dtype_name
        self.model = object()
        self.load_seconds = 0.25
        self.calls: list[dict[str, Any]] = []

    def load(self) -> None:
        self.model = object()

    def unload(self) -> None:
        self.model = None

    def device_placement(self) -> list[str]:
        return ["cpu"]

    def generate(self, frame: Image.Image, prompt: str, max_new_tokens: int, **kwargs: Any):
        self.calls.append(
            {
                "frame": frame,
                "prompt": prompt,
                "max_new_tokens": max_new_tokens,
                **kwargs,
            }
        )
        return "A test scene.", {
            "elapsed_seconds": 1.2345,
            "generated_tokens": 12,
            "tokens_per_second": 9.72,
            "peak_cuda_gib": 3.456,
        }


class FakeDetector:
    def predict(self, frame: Image.Image, threshold: float, labels: str) -> DetectorResult:
        assert frame.mode == "RGB"
        assert threshold == 0.5
        assert labels == "person, cup"
        return DetectorResult(
            (
                Detection("person", 0.96, (2, 2, 30, 44)),
                Detection("cup", 0.81, (32, 18, 52, 42)),
            ),
            0.025,
        )

    def unload(self) -> None:
        pass


class FailingRunner(FakeRunner):
    def generate(self, frame: Image.Image, prompt: str, max_new_tokens: int, **kwargs: Any):
        raise RuntimeError("test inference failure")


def test_closed_ice_transport_guard_skips_late_stun_retry() -> None:
    from aioice import ice

    class ClosedTransport:
        def is_closing(self) -> bool:
            return True

        def sendto(self, data: bytes, addr: tuple[str, int]) -> None:
            raise AssertionError("closed transport must not be used")

    guard_closed_ice_transport()
    guard_closed_ice_transport()
    protocol = object.__new__(ice.StunProtocol)
    protocol.transport = ClosedTransport()  # type: ignore[assignment]

    protocol.send_stun(object(), ("127.0.0.1", 3478))  # type: ignore[arg-type]


def test_suggested_questions_are_unique_samples_from_the_pool() -> None:
    questions = sample_suggested_questions(3)

    assert len(questions) == 3
    assert len(set(questions)) == 3
    assert set(questions) <= set(SUGGESTED_QUESTIONS)


def test_webcam_session_preserves_text_history() -> None:
    runner = FakeRunner()
    session = WebcamSession(runner)  # type: ignore[arg-type]
    frame = Image.new("RGB", (64, 48))
    history = [{"role": "user", "content": "Earlier question"}]

    display, state, metrics, cleared_prompt, status = session.ask(
        frame, "example/model", "What is here?", history, 80, True
    )

    assert display == state
    assert state[-1] == {"role": "assistant", "content": "A test scene."}
    assert runner.calls[0]["history"] == history
    assert runner.calls[0]["enable_thinking"] is True
    assert metrics["model"] == "example/model"
    assert metrics["peak_cuda_gib"] == 3.46
    assert metrics["request_type"] == "manual_question"
    assert session._last_narration == ""
    assert cleared_prompt == ""
    assert status == "Loaded `example/model`."


def test_webcam_session_reports_a_missing_frame_without_raising() -> None:
    session = WebcamSession(FakeRunner())  # type: ignore[arg-type]

    display, state, metrics, prompt, status = session.ask(
        None, "example/model", "What is here?", [], 64, False
    )

    assert "No live frame" in display[-1]["content"]
    assert state == []
    assert metrics == {}
    assert prompt == "What is here?"
    assert status == "Camera frame unavailable; the model was not run."


def test_webcam_session_renders_model_errors_without_losing_history() -> None:
    session = WebcamSession(FailingRunner())  # type: ignore[arg-type]
    history = [{"role": "assistant", "content": "Earlier answer"}]

    display, state, metrics, prompt, status = session.ask(
        Image.new("RGB", (64, 48)),
        "example/model",
        "Try this question",
        history,
        64,
        False,
    )

    assert "Model error: RuntimeError: test inference failure" in display[-1]["content"]
    assert state == history
    assert metrics == {}
    assert prompt == "Try this question"
    assert status == display[-1]["content"]
    assert not session._manual_request_active.is_set()


def test_live_observer_can_be_paused() -> None:
    session = WebcamSession(FakeRunner())  # type: ignore[arg-type]

    frame = Image.new("RGB", (64, 48))
    latest, caption, metrics, status, camera_status = session.observe(
        frame, "example/model", "Describe", False, 64
    )

    assert latest is frame
    assert caption == "Live observation is paused."
    assert metrics == {}
    assert status == "Loaded `example/model`."
    assert camera_status == "Camera ready."


def test_switch_model_unloads_the_previous_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    original = FakeRunner()
    session = WebcamSession(original, "float32")  # type: ignore[arg-type]
    monkeypatch.setattr(webapp, "VLMRunner", FakeRunner)

    status, display, state, metrics = session.switch_model("other/model")

    assert original.model is None
    assert session.runner.model_id == "other/model"
    assert session.runner.dtype_name == "float32"  # type: ignore[attr-defined]
    assert status == "Loaded `other/model` in 0.25s on cpu."
    assert display == state == []
    assert metrics == {}


def test_monitor_combines_detection_and_vlm_outputs() -> None:
    runner = FakeRunner()
    session = WebcamSession(runner, detector=FakeDetector())  # type: ignore[arg-type]
    frame = Image.new("RGB", (64, 48), "white")

    (
        latest,
        annotated,
        caption,
        metrics,
        model_status,
        camera_status,
        object_panel,
        heatmap,
        event_log,
    ) = session.monitor(
        frame,
        "example/model",
        "Describe",
        True,
        64,
        5,
        True,
        0.5,
        "person, cup",
    )

    assert latest is not frame
    assert annotated is not None and annotated.size == frame.size
    assert caption == "### LIVE NARRATION — ACTIVE\n\nA test scene."
    assert metrics["detected_objects"] == 2
    assert metrics["detector_fps"] == 40.0
    assert metrics["request_type"] == "live_narration"
    assert model_status == "Loaded `example/model`."
    assert "RF-DETR 40.0 FPS" in camera_status
    assert "live narration on" in camera_status
    assert "person" in object_panel and "cup" in object_panel
    assert heatmap is not None and heatmap.size == (288, 180)
    assert "DETECT" in event_log and "NARRATE" in event_log


def test_live_narration_pauses_while_a_manual_question_is_active() -> None:
    runner = FakeRunner()
    session = WebcamSession(runner, detector=FakeDetector())  # type: ignore[arg-type]
    session._manual_request_active.set()

    result = session.monitor(
        Image.new("RGB", (64, 48), "white"),
        "example/model",
        "Describe",
        True,
        64,
        5,
        True,
        0.5,
        "person, cup",
    )

    assert runner.calls == []
    assert "LIVE NARRATION — PAUSED" in result[2]
    assert "answering manual question" in result[5]


def test_live_narration_errors_are_visible_in_the_panel() -> None:
    session = WebcamSession(  # type: ignore[arg-type]
        FailingRunner(),
        detector=FakeDetector(),
    )

    result = session.monitor(
        Image.new("RGB", (64, 48), "white"),
        "example/model",
        "Describe",
        True,
        64,
        5,
        True,
        0.5,
        "person, cup",
    )

    assert "LIVE NARRATION — ERROR" in result[2]
    assert "RuntimeError: test inference failure" in result[2]
    assert "live narration error" in result[5]
