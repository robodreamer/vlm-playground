from __future__ import annotations

import argparse
import random
import threading
import time
from collections import Counter, deque
from typing import TYPE_CHECKING

from PIL import Image

from .detector import (
    RFDETRDetector,
    annotate_frame,
    build_heatmap,
    render_object_panel,
)
from .runner import MODEL_ALIASES, VLMRunner, resolve_model

if TYPE_CHECKING:
    import gradio as gr


SUGGESTED_QUESTIONS = (
    "Describe the current scene in one precise sentence.",
    "What are the people in view doing right now?",
    "List and count the distinct visible objects.",
    "What object is closest to the camera?",
    "Explain the spatial relationships between the main objects.",
    "Read and transcribe all clearly visible text.",
    "What are the dominant colors and materials in this scene?",
    "Are there any visible safety hazards or things requiring attention?",
    "What kind of place is this, based only on visible evidence?",
    "What is happening in the foreground versus the background?",
    "Describe this view for someone who cannot see it.",
    "What looks unusual or noteworthy in the current frame?",
    "Which detected objects seem most important to the scene, and why?",
    "What details might a fast object detector have missed?",
    "Summarize the scene using only directly observable facts.",
    "What useful follow-up question should I ask about this view?",
)


def sample_suggested_questions(count: int = 3) -> tuple[str, ...]:
    if not 1 <= count <= len(SUGGESTED_QUESTIONS):
        raise ValueError(f"count must be between 1 and {len(SUGGESTED_QUESTIONS)}")
    return tuple(random.SystemRandom().sample(SUGGESTED_QUESTIONS, count))


def guard_closed_ice_transport() -> None:
    """Prevent late STUN retries from writing to a closed asyncio UDP transport."""
    from aioice import ice

    current = ice.StunProtocol.send_stun
    if getattr(current, "_vlm_closed_transport_guard", False):
        return

    def send_stun(self: object, message: object, addr: tuple[str, int]) -> None:
        transport = getattr(self, "transport", None)
        is_closing = getattr(transport, "is_closing", lambda: False)
        if transport is None or is_closing():
            return
        try:
            current(self, message, addr)  # type: ignore[arg-type]
        except AttributeError:
            transport = getattr(self, "transport", None)
            if (
                transport is None
                or getattr(transport, "is_closing", lambda: False)()
                or getattr(transport, "_sock", object()) is None
                or getattr(transport, "_loop", object()) is None
            ):
                return
            raise

    send_stun._vlm_closed_transport_guard = True  # type: ignore[attr-defined]
    ice.StunProtocol.send_stun = send_stun  # type: ignore[method-assign]


class WebcamSession:
    """Serialize access to one loaded model and maintain browser-friendly chat state."""

    def __init__(
        self,
        runner: VLMRunner,
        dtype_name: str = "auto",
        detector: RFDETRDetector | None = None,
    ) -> None:
        self.runner = runner
        self.dtype_name = dtype_name
        self.detector = detector or RFDETRDetector()
        self._model_lock = threading.RLock()
        self._manual_request_active = threading.Event()
        self._last_live_analysis = 0.0
        self._last_dashboard_update = 0.0
        self._last_narration = ""
        self._last_narration_error = ""
        self._last_vlm_metrics: dict[str, object] = {}
        self._last_detection_signature: tuple[tuple[str, int], ...] = ()
        self._events: deque[str] = deque(maxlen=12)

    def _model_status(self) -> str:
        if getattr(self.runner, "model", True) is None:
            return f"Selected `{self.runner.model_id}`; weights load on first use."
        return f"Loaded `{self.runner.model_id}`."

    def _log_event(self, message: str) -> None:
        self._events.append(f"{time.strftime('%H:%M:%S')}  {message}")

    def ensure_model(self, requested_model: str) -> str:
        requested_model = requested_model.strip()
        if not requested_model:
            raise ValueError("Choose a model alias or enter a Hugging Face checkpoint ID.")
        model_id = resolve_model(requested_model)

        with self._model_lock:
            loaded_model = getattr(self.runner, "model", True)
            if self.runner.model_id == model_id and loaded_model is not None:
                return self._model_status()

            self.runner.unload()
            self.runner = VLMRunner(requested_model, self.dtype_name)
            self.runner.load()
            placement = ", ".join(self.runner.device_placement())
            return (
                f"Loaded `{self.runner.model_id}` in {self.runner.load_seconds:.2f}s "
                f"on {placement}."
            )

    def switch_model(
        self, requested_model: str
    ) -> tuple[str, list[object], list[object], dict[str, object]]:
        try:
            status = self.ensure_model(requested_model)
        except Exception as exc:  # noqa: BLE001 - surface load errors in the page
            status = f"⚠️ Model switch failed: {type(exc).__name__}: {exc}"
            self._log_event(status)
            return status, [], [], {}
        self._last_narration = ""
        self._last_narration_error = ""
        self._last_vlm_metrics = {}
        self._log_event(f"MODEL  {self.runner.model_id}")
        return status, [], [], {}

    def _infer(
        self,
        frame: Image.Image | None,
        requested_model: str,
        prompt: str,
        max_new_tokens: float,
        *,
        history: list[dict[str, str]] | None = None,
        enable_thinking: bool = False,
    ) -> tuple[str, dict[str, object]]:
        if frame is None:
            raise ValueError("Start the live monitor and allow camera access before asking.")
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("Enter a question or instruction for the current webcam frame.")

        with self._model_lock:
            self.ensure_model(requested_model)
            response, raw_metrics = self.runner.generate(
                frame,
                prompt,
                int(max_new_tokens),
                history=history,
                enable_thinking=enable_thinking,
            )
        metrics: dict[str, object] = {
            "model": self.runner.model_id,
            "elapsed_seconds": round(float(raw_metrics["elapsed_seconds"]), 3),
            "generated_tokens": int(raw_metrics["generated_tokens"]),
            "tokens_per_second": round(float(raw_metrics["tokens_per_second"]), 2),
            "peak_cuda_gib": (
                round(float(raw_metrics["peak_cuda_gib"]), 2)
                if raw_metrics["peak_cuda_gib"] is not None
                else None
            ),
        }
        return response, metrics

    def ask(
        self,
        frame: Image.Image | None,
        requested_model: str,
        prompt: str,
        history: list[dict[str, str]] | None,
        max_new_tokens: float,
        enable_thinking: bool,
    ) -> tuple[
        list[dict[str, str]],
        list[dict[str, str]],
        dict[str, object],
        str,
        str,
    ]:
        history = list(history or [])
        if frame is None:
            message = (
                "⚠️ No live frame is available yet. Start the live monitor, grant browser "
                "permission, and wait for **Camera ready** before asking."
            )
            return (
                [*history, {"role": "assistant", "content": message}],
                history,
                {},
                prompt,
                "Camera frame unavailable; the model was not run.",
            )
        if not prompt.strip():
            message = "⚠️ Enter a question or instruction for the current webcam frame."
            return (
                [*history, {"role": "assistant", "content": message}],
                history,
                {},
                prompt,
                f"Loaded `{self.runner.model_id}`.",
            )
        self._manual_request_active.set()
        self._log_event(f"QUESTION START  {prompt.strip()[:90]}")
        try:
            response, metrics = self._infer(
                frame,
                requested_model,
                prompt,
                max_new_tokens,
                history=history,
                enable_thinking=enable_thinking,
            )
        except Exception as exc:  # noqa: BLE001 - render inference errors in the chat
            message = f"⚠️ Model error: {type(exc).__name__}: {exc}"
            self._log_event(message)
            return (
                [*history, {"role": "assistant", "content": message}],
                history,
                {},
                prompt,
                message,
            )
        finally:
            self._manual_request_active.clear()
        metrics["request_type"] = "manual_question"
        self._last_vlm_metrics = metrics
        self._log_event(f"QUESTION  {response[:110]}")
        updated = [
            *history,
            {"role": "user", "content": prompt.strip()},
            {"role": "assistant", "content": response},
        ]
        return updated, updated, metrics, "", f"Loaded `{self.runner.model_id}`."

    def observe(
        self,
        frame: Image.Image | None,
        requested_model: str,
        prompt: str,
        enabled: bool,
        max_new_tokens: float,
    ) -> tuple[Image.Image | None, str, dict[str, object], str, str]:
        if frame is None:
            return (
                None,
                "Live observation is paused.",
                {},
                f"Loaded `{self.runner.model_id}`.",
                "Live monitor stopped — start it and grant browser camera permission.",
            )
        if not enabled:
            return (
                frame,
                "Live observation is paused.",
                {},
                self._model_status(),
                "Camera ready.",
            )
        response, metrics = self._infer(frame, requested_model, prompt, max_new_tokens)
        return (
            frame,
            response,
            metrics,
            self._model_status(),
            "Camera ready — live analysis active.",
        )

    def monitor(
        self,
        frame: Image.Image | None,
        requested_model: str,
        prompt: str,
        live_enabled: bool,
        max_new_tokens: float,
        analysis_interval: float,
        detector_enabled: bool,
        threshold: float,
        label_filter: str,
    ) -> tuple[
        Image.Image | None,
        Image.Image | None,
        str,
        dict[str, object],
        str,
        str,
        str,
        Image.Image | None,
        str,
    ]:
        if frame is None:
            narration = (
                "### LIVE NARRATION — WAITING\n\nStart the camera to begin."
                if live_enabled
                else (
                    "### LIVE NARRATION — OFF\n\n"
                    "Turn on the checkbox for periodic scene summaries."
                )
            )
            return (
                None,
                None,
                narration,
                self._last_vlm_metrics,
                self._model_status(),
                "Live monitor stopped — start it and grant browser camera permission.",
                render_object_panel(()),
                None,
                "\n".join(reversed(self._events)),
            )

        raw_frame = frame.convert("RGB")
        detections = ()
        detector_seconds: float | None = None
        detector_error = ""
        if detector_enabled:
            try:
                result = self.detector.predict(raw_frame, float(threshold), label_filter)
                detections = result.detections
                detector_seconds = result.elapsed_seconds
            except Exception as exc:  # noqa: BLE001 - keep the camera stream alive
                detector_error = f"RF-DETR error: {type(exc).__name__}: {exc}"
                self._log_event(detector_error)

        signature = tuple(sorted(Counter(item.label for item in detections).items()))
        if signature != self._last_detection_signature:
            summary = ", ".join(f"{label}×{count}" for label, count in signature)
            self._log_event(f"DETECT  {summary or 'scene clear'}")
            self._last_detection_signature = signature

        now = time.monotonic()
        manual_question_active = self._manual_request_active.is_set()
        if (
            live_enabled
            and not manual_question_active
            and now - self._last_live_analysis >= float(analysis_interval)
        ):
            self._last_live_analysis = now
            try:
                response, metrics = self._infer(
                    raw_frame,
                    requested_model,
                    prompt,
                    max_new_tokens,
                )
                metrics["request_type"] = "live_narration"
                self._last_narration = response
                self._last_narration_error = ""
                self._last_vlm_metrics = metrics
                self._log_event(f"NARRATE  {response[:110]}")
            except Exception as exc:  # noqa: BLE001 - report model errors inside the UI
                self._last_narration_error = f"{type(exc).__name__}: {exc}"
                self._log_event(f"NARRATION ERROR  {self._last_narration_error}")

        metrics = dict(self._last_vlm_metrics)
        metrics.update(
            {
                "detector": "RF-DETR Nano" if detector_enabled else "disabled",
                "detected_objects": len(detections),
                "detector_latency_ms": (
                    round(detector_seconds * 1000, 2) if detector_seconds is not None else None
                ),
                "detector_fps": (
                    round(1 / detector_seconds, 1) if detector_seconds else None
                ),
            }
        )
        if not live_enabled:
            caption = (
                "### LIVE NARRATION — OFF\n\n"
                "Turn on the checkbox for periodic scene summaries."
            )
        elif manual_question_active:
            caption = (
                "### LIVE NARRATION — PAUSED\n\n"
                "Answering your manual question first. Narration resumes automatically."
            )
        elif self._last_narration_error:
            caption = (
                "### LIVE NARRATION — ERROR\n\n"
                f"{self._last_narration_error}\n\nRetrying at the next interval."
            )
        elif self._last_narration:
            caption = f"### LIVE NARRATION — ACTIVE\n\n{self._last_narration}"
        else:
            caption = "### LIVE NARRATION — WAITING\n\nWaiting for the first summary."
        annotated = annotate_frame(raw_frame, detections)
        camera_status = "Camera ready"
        if detector_seconds:
            camera_status += f" · RF-DETR {1 / detector_seconds:.1f} FPS · {len(detections)} objects"
        elif detector_error:
            camera_status += f" · {detector_error}"
        elif not detector_enabled:
            camera_status += " · detector paused"
        if manual_question_active:
            camera_status += " · answering manual question; narration paused"
        elif live_enabled and self._last_narration_error:
            camera_status += " · live narration error"
        elif live_enabled:
            camera_status += " · live narration on"

        return (
            raw_frame,
            annotated,
            caption,
            metrics,
            self._model_status(),
            camera_status,
            render_object_panel(detections),
            build_heatmap(raw_frame.size, detections),
            "\n".join(reversed(self._events)),
        )

    def monitor_stream(
        self,
        frame: object,
        requested_model: str,
        prompt: str,
        live_enabled: bool,
        max_new_tokens: float,
        analysis_interval: float,
        detector_enabled: bool,
        threshold: float,
        label_filter: str,
    ) -> object:
        """Process one transient WebRTC frame and return its annotated counterpart."""
        import numpy as np
        from fastrtc import AdditionalOutputs

        bgr_frame = np.asarray(frame, dtype=np.uint8)
        if bgr_frame.ndim != 3 or bgr_frame.shape[2] < 3:
            raise ValueError(f"Expected a BGR video frame, received shape {bgr_frame.shape}.")
        rgb_frame = np.ascontiguousarray(bgr_frame[:, :, :3][:, :, ::-1])
        result = self.monitor(
            Image.fromarray(rgb_frame, mode="RGB"),
            requested_model,
            prompt,
            live_enabled,
            max_new_tokens,
            analysis_interval,
            detector_enabled,
            threshold,
            label_filter,
        )
        annotated = result[1]
        if annotated is None:
            annotated = Image.fromarray(rgb_frame, mode="RGB")
        annotated_bgr = np.ascontiguousarray(np.asarray(annotated)[:, :, ::-1])

        now = time.monotonic()
        if now - self._last_dashboard_update < 0.25:
            return annotated_bgr
        self._last_dashboard_update = now
        return annotated_bgr, AdditionalOutputs(
            result[0],
            result[2],
            result[3],
            result[4],
            result[5],
            result[6],
            result[7],
            result[8],
        )


MONITOR_CSS = """
.gradio-container {
  --font: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
  --body-background-fill: #0b0f14;
  --background-fill-primary: #111720;
  --background-fill-secondary: #171f2a;
  --block-background-fill: #111720;
  --block-border-color: #303b49;
  --border-color-primary: #303b49;
  --body-text-color: #eee9df;
  --body-text-color-subdued: #9ba7b5;
  --input-background-fill: #0d131b;
  --input-border-color: #3b4756;
  --input-placeholder-color: #657181;
  --button-primary-background-fill: #f06a32;
  --button-primary-background-fill-hover: #ff7b3f;
  --button-primary-text-color: #111318;
  --button-secondary-background-fill: #1b2430;
  --button-secondary-background-fill-hover: #253140;
  --button-secondary-text-color: #eee9df;
  --checkbox-background-color-selected: #f06a32;
  --slider-color: #f06a32;
  --color-accent: #3ed6bf;
  background: #0b0f14 !important;
  color: #eee9df !important;
  max-width: 1800px !important;
  padding: 18px 22px !important;
}
.gradio-container .prose,
.gradio-container label,
.gradio-container input,
.gradio-container textarea { color: #eee9df; }
.gradio-container input,
.gradio-container textarea { caret-color: #3ed6bf; }
#monitor-header {
  border-bottom: 1px solid #303b49;
  color: #eee9df;
  letter-spacing: .12em;
  padding: 6px 2px 16px;
}
#monitor-header h1 { color: #f06a32 !important; font-size: 17px; margin: 0; }
#monitor-header p { color: #9ba7b5 !important; margin-top: 6px; }
#camera-help {
  background: #201b15;
  border: 1px solid #60462e;
  border-left: 3px solid #f0a24a;
  border-radius: 6px;
  color: #f2d6ad;
  padding: 10px 12px;
}
#camera-help, #camera-help * { color: #f2d6ad !important; }
#camera-status, #camera-status * { color: #3ed6bf !important; }
#model-status, #model-status * { color: #b9c3cf !important; }
#monitor-feed {
  background: #05070a;
  border: 1px solid #3a4655;
  border-radius: 6px;
  box-shadow: 0 16px 42px rgb(0 0 0 / 28%);
}
#monitor-feed video { object-fit: contain !important; }
#monitor-sidebar {
  border-right: 1px solid #303b49;
  padding-right: 16px;
}
#live-narration-panel {
  background: #101a1d;
  border: 1px solid #28564f;
  border-left: 4px solid #3ed6bf;
  border-radius: 6px;
  color: #e8f5f1;
  padding: 10px 14px 12px;
}
#live-narration-panel, #live-narration-panel * { color: #e8f5f1 !important; }
#live-narration-panel .styler,
#live-narration-panel .form,
#live-narration-panel .block {
  background: transparent !important;
  border: 0 !important;
}
#live-narration-toggle {
  background: transparent !important;
  border: 0 !important;
  padding: 0 !important;
}
#live-caption {
  background: transparent;
  border: 0;
  color: #e8f5f1;
  font-size: 16px;
  min-height: 54px;
  padding: 4px 4px 0;
}
#live-caption h3 {
  color: #3ed6bf !important;
  font-size: 13px;
  letter-spacing: .12em;
  margin: 0 0 6px;
}
#model-switcher {
  background: #0b0f14;
  border-bottom: 1px solid #303b49;
  padding: 10px 0 12px;
  position: sticky;
  top: 0;
  z-index: 10;
}
#suggested-questions {
  background: #111923;
  border: 1px solid #303b49;
  border-radius: 6px;
  padding: 12px;
}
#suggested-questions h3 { color: #f0a24a !important; }
.suggestion-button {
  background: #1a2430 !important;
  border: 1px solid #3a4757 !important;
  color: #dce3ea !important;
  min-height: 62px;
  white-space: normal !important;
}
.suggestion-button:hover {
  background: #233142 !important;
  border-color: #3ed6bf !important;
}
.object-panel { border-top: 1px solid #303b49; padding-top: 12px; }
.eyebrow { color: #9ba7b5; font-size: 12px; font-weight: 700; letter-spacing: .16em; }
.object-total { color: #f06a32; font-size: 42px; font-weight: 800; line-height: 1; margin: 8px 0 12px; }
.object-row { border-bottom: 1px solid #293442; display: flex; justify-content: space-between; padding: 5px 0; }
.object-row span { text-transform: uppercase; }
.object-row b { color: #3ed6bf; }
.object-empty { color: #7f8b99; font-size: 12px; padding: 8px 0; }
footer { display: none !important; }
"""


def build_app(session: WebcamSession) -> gr.Blocks:
    try:
        import gradio as gr
        from fastrtc import VideoStreamHandler, WebRTC
    except ImportError as exc:  # pragma: no cover - exercised in base-only installations
        raise SystemExit(
            "The webcam app requires the webapp extra: uv sync --extra webapp"
        ) from exc
    guard_closed_ice_transport()

    is_loaded = getattr(session.runner, "model", True) is not None
    initial_status = (
        f"Loaded `{session.runner.model_id}`."
        if is_loaded
        else (
            f"Selected `{session.runner.model_id}`. It loads on the first question; "
            "changing the selection switches immediately."
        )
    )

    with gr.Blocks(
        title="Situation Monitor — Local VLM Lab",
        fill_height=True,
        css=MONITOR_CSS,
    ) as app:
        gr.Markdown(
            "# SITUATION—MONITOR—01\n"
            "LOCAL DETECTION + VISION-LANGUAGE ANALYSIS",
            elem_id="monitor-header",
        )
        conversation = gr.State([])
        latest_frame = gr.State(None)
        resume_live_after_question = gr.State(False)

        with gr.Row(elem_id="model-switcher"):
            model_choice = gr.Dropdown(
                choices=list(MODEL_ALIASES),
                value=next(
                    (
                        alias
                        for alias, model_id in MODEL_ALIASES.items()
                        if model_id == session.runner.model_id
                    ),
                    session.runner.model_id,
                ),
                allow_custom_value=True,
                label="Active VLM — select another model to switch immediately",
            )
        model_status = gr.Markdown(initial_status, elem_id="model-status")

        with gr.Row():
            with gr.Column(scale=3, elem_id="monitor-sidebar"):
                gr.Markdown(
                    "**Click Access Webcam, allow camera access, then click Start live "
                    "monitor.**  \n"
                    "Frames are processed transiently over WebRTC; no video is recorded "
                    "or saved.",
                    elem_id="camera-help",
                )
                camera_status = gr.Markdown(
                    "Live monitor stopped — click Start live monitor.",
                    elem_id="camera-status",
                )
                with gr.Accordion("Detection controls", open=True):
                    detector_enabled = gr.Checkbox(
                        label="RF-DETR Nano bounding boxes", value=True
                    )
                    detection_threshold = gr.Slider(
                        0.1, 0.9, value=0.45, step=0.05, label="Confidence threshold"
                    )
                    label_filter = gr.Textbox(
                        label="Filter labels",
                        placeholder="person, cup, book (blank shows all)",
                    )
                object_panel = gr.HTML(render_object_panel(()))
                gr.Markdown("### HEAT MAP")
                heatmap = gr.Image(
                    value=build_heatmap((640, 360), ()),
                    show_label=False,
                    interactive=False,
                    height=190,
                )
                gr.Markdown("### EVENT LOG")
                event_log = gr.Textbox(
                    show_label=False,
                    interactive=False,
                    lines=8,
                    max_lines=8,
                )

            with gr.Column(scale=8):
                camera = WebRTC(
                    label="Live annotated monitor",
                    show_label=False,
                    mode="send-receive",
                    modality="video",
                    button_labels={
                        "start": "Start live monitor",
                        "stop": "Stop live monitor",
                        "waiting": "Starting live monitor…",
                    },
                    track_constraints={
                        "facingMode": "user",
                        "width": {"ideal": 1280},
                        "height": {"ideal": 720},
                        "frameRate": {"ideal": 30},
                    },
                    full_screen=False,
                    height=600,
                    elem_id="monitor-feed",
                )
                with gr.Group(elem_id="live-narration-panel"):
                    live_enabled = gr.Checkbox(
                        label="Enable live narration",
                        value=False,
                        elem_id="live-narration-toggle",
                    )
                    live_caption = gr.Markdown(
                        "### LIVE NARRATION — OFF\n\n"
                        "Turn on the checkbox above for periodic scene summaries.",
                        elem_id="live-caption",
                    )
                with gr.Accordion("Narration settings", open=False):
                    live_prompt = gr.Textbox(
                        label="Live instruction",
                        value=(
                            "Briefly describe what is happening. Mention important objects, "
                            "spatial relationships, actions, and any clearly visible text."
                        ),
                        lines=3,
                    )
                    live_tokens = gr.Slider(
                        16, 256, value=64, step=8, label="Live max new tokens"
                    )
                    analysis_interval = gr.Slider(
                        2, 30, value=5, step=1, label="Narration interval (seconds)"
                    )
                with gr.Accordion("Ask about the current frame", open=True):
                    with gr.Group(elem_id="suggested-questions"):
                        gr.Markdown(
                            "### Suggested questions\n"
                            "Click one to ask it immediately using the latest live frame."
                        )
                        initial_questions = sample_suggested_questions()
                        with gr.Row():
                            suggestion_buttons = [
                                gr.Button(
                                    question,
                                    size="sm",
                                    elem_classes=["suggestion-button"],
                                )
                                for question in initial_questions
                            ]
                        refresh_suggestions = gr.Button(
                            "🎲 Sample different questions",
                            size="sm",
                        )
                    chatbot = gr.Chatbot(
                        label="Manual question answers",
                        type="messages",
                        height=220,
                        placeholder="Wait for Camera ready, then ask about the current view.",
                        elem_id="visual-conversation",
                        visible=False,
                    )
                    prompt = gr.Textbox(
                        label="Question or instruction",
                        placeholder="What is the person holding?",
                        lines=2,
                    )
                    with gr.Row():
                        ask_button = gr.Button("Ask about this frame", variant="primary")
                        clear_button = gr.Button("Clear conversation")
                    with gr.Accordion("Generation controls", open=False):
                        max_new_tokens = gr.Slider(
                            16, 512, value=128, step=8, label="Max new tokens"
                        )
                        enable_thinking = gr.Checkbox(
                            label="Enable model reasoning (slower)", value=False
                        )
                with gr.Accordion("Performance telemetry", open=False):
                    metrics = gr.JSON(label="Latest detector and VLM metrics")

        ask_inputs = [
            latest_frame,
            model_choice,
            prompt,
            conversation,
            max_new_tokens,
            enable_thinking,
        ]
        ask_outputs = [chatbot, conversation, metrics, prompt, model_status]

        def ask_for_ui(
            frame: Image.Image | None,
            requested_model: str,
            question: str,
            history: list[dict[str, str]] | None,
            token_limit: float,
            thinking: bool,
        ) -> tuple[
            dict[str, object],
            list[dict[str, str]],
            dict[str, object],
            str,
            str,
        ]:
            display, state, latest_metrics, next_prompt, status = session.ask(
                frame,
                requested_model,
                question,
                history,
                token_limit,
                thinking,
            )
            return (
                gr.update(value=display, visible=True),
                state,
                latest_metrics,
                next_prompt,
                status,
            )

        def switch_model_for_ui(
            requested_model: str,
        ) -> tuple[str, dict[str, object], list[object], dict[str, object]]:
            status, _display, state, latest_metrics = session.switch_model(requested_model)
            return (
                status,
                gr.update(value=[], visible=False),
                state,
                latest_metrics,
            )

        def pause_live_for_question(
            was_enabled: bool,
        ) -> tuple[bool, dict[str, object], dict[str, object]]:
            return (
                was_enabled,
                gr.update(value=False),
                gr.update(
                    value=(
                        "### LIVE NARRATION — PAUSED\n\n"
                        "A manual question has priority. Narration resumes afterward."
                    )
                ),
            )

        def narration_toggle_message(enabled: bool) -> dict[str, object]:
            if enabled:
                return gr.update(
                    value=(
                        "### LIVE NARRATION — STARTING\n\n"
                        "Waiting for the next camera frame. The selected model loads if needed."
                    )
                )
            return gr.update(
                value=(
                    "### LIVE NARRATION — OFF\n\n"
                    "Turn on the checkbox for periodic scene summaries."
                )
            )

        def restore_live_after_question(
            was_enabled: bool,
        ) -> tuple[dict[str, object], dict[str, object]]:
            if was_enabled:
                return (
                    gr.update(value=True),
                    gr.update(
                        value=(
                            "### LIVE NARRATION — RESUMING\n\n"
                            "Waiting for the next periodic summary."
                        )
                    ),
                )
            return (
                gr.update(value=False),
                gr.update(
                    value=(
                        "### LIVE NARRATION — OFF\n\n"
                        "Turn on the checkbox for periodic scene summaries."
                    )
                ),
            )

        live_enabled.input(
            narration_toggle_message,
            inputs=live_enabled,
            outputs=live_caption,
            queue=False,
        )

        model_choice.change(
            switch_model_for_ui,
            inputs=model_choice,
            outputs=[model_status, chatbot, conversation, metrics],
            concurrency_limit=1,
            concurrency_id="vlm-inference",
        )
        ask_event = ask_button.click(
            pause_live_for_question,
            inputs=live_enabled,
            outputs=[resume_live_after_question, live_enabled, live_caption],
            queue=False,
        ).then(
            ask_for_ui,
            inputs=ask_inputs,
            outputs=ask_outputs,
            concurrency_limit=1,
            concurrency_id="vlm-inference",
        )
        ask_event.then(
            restore_live_after_question,
            inputs=resume_live_after_question,
            outputs=[live_enabled, live_caption],
            queue=False,
        )
        submit_event = prompt.submit(
            pause_live_for_question,
            inputs=live_enabled,
            outputs=[resume_live_after_question, live_enabled, live_caption],
            queue=False,
        ).then(
            ask_for_ui,
            inputs=ask_inputs,
            outputs=ask_outputs,
            concurrency_limit=1,
            concurrency_id="vlm-inference",
        )
        submit_event.then(
            restore_live_after_question,
            inputs=resume_live_after_question,
            outputs=[live_enabled, live_caption],
            queue=False,
        )

        def question_updates() -> tuple[dict[str, object], ...]:
            return tuple(
                gr.update(value=question) for question in sample_suggested_questions()
            )

        refresh_suggestions.click(
            question_updates,
            outputs=suggestion_buttons,
            queue=False,
        )
        for suggestion_button in suggestion_buttons:
            suggestion_event = (
                suggestion_button.click(
                    lambda question: question,
                    inputs=suggestion_button,
                    outputs=prompt,
                    queue=False,
                )
                .then(
                    pause_live_for_question,
                    inputs=live_enabled,
                    outputs=[
                        resume_live_after_question,
                        live_enabled,
                        live_caption,
                    ],
                    queue=False,
                )
                .then(
                    ask_for_ui,
                    inputs=ask_inputs,
                    outputs=ask_outputs,
                    concurrency_limit=1,
                    concurrency_id="vlm-inference",
                )
            )
            restore_event = suggestion_event.then(
                restore_live_after_question,
                inputs=resume_live_after_question,
                outputs=[live_enabled, live_caption],
                queue=False,
            )
            restore_event.then(
                question_updates,
                outputs=suggestion_buttons,
                queue=False,
            )
        clear_button.click(
            lambda: (gr.update(value=[], visible=False), [], {}, ""),
            outputs=[chatbot, conversation, metrics, prompt],
            queue=False,
        )
        camera.stream(
            VideoStreamHandler(session.monitor_stream, fps=30, skip_frames=True),
            inputs=[
                camera,
                model_choice,
                live_prompt,
                live_enabled,
                live_tokens,
                analysis_interval,
                detector_enabled,
                detection_threshold,
                label_filter,
            ],
            outputs=[camera],
            concurrency_limit=1,
            concurrency_id="camera-stream",
        )
        camera.on_additional_outputs(
            lambda *values: values,
            outputs=[
                latest_frame,
                live_caption,
                metrics,
                model_status,
                camera_status,
                object_panel,
                heatmap,
                event_log,
            ],
            queue=False,
            show_progress="hidden",
        )

    return app


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a local VLM webcam web app")
    parser.add_argument("--model", default="gemma4-e2b")
    parser.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "float16", "float32"),
        default="auto",
    )
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    runner = VLMRunner(args.model, args.dtype)
    print(f"Starting with {runner.model_id} selected; weights load on first use.")
    session = WebcamSession(runner, args.dtype)
    app = build_app(session)
    try:
        app.queue(default_concurrency_limit=1).launch(
            server_name=args.server_name,
            server_port=args.port,
            share=args.share,
            inbrowser=not args.no_browser,
        )
    finally:
        session.runner.unload()
        session.detector.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
