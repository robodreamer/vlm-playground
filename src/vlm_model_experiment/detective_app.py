from __future__ import annotations

import argparse
import threading
from pathlib import Path

from .ollama_runner import LATEST_QWEN_OLLAMA_ALIAS, OllamaVLMRunner
from .video_detective import investigate_video
from .visual_detective import investigate

ASSETS = Path(__file__).with_name("assets") / "detective"
PHOTO_SAMPLE = ASSETS / "workshop_mystery.png"
VIDEO_SAMPLE = ASSETS / "studio_security.mp4"
PHOTO_QUESTION = "What most likely caused the blue paint spill, and what visual clues support it?"
VIDEO_QUESTION = (
    "Who moved the yellow parcel, where did it end up, and what knocked over the blue mug?"
)
PHOTO_EXAMPLES = (
    (PHOTO_SAMPLE, PHOTO_QUESTION),
    (
        ASSETS / "real_workshop.jpg",
        "What is the person doing, and which parts of the scene support your inference?",
    ),
    (
        ASSETS / "fruit_stand.jpg",
        "Which produce types dominate the display, and how are they spatially arranged?",
    ),
)
VIDEO_EXAMPLES = (
    (VIDEO_SAMPLE, VIDEO_QUESTION, 8),
    (
        ASSETS / "cat_approach.mp4",
        "Build a timeline of the cat's behavior, including when it gets closest to the camera and what happens afterward.",
        8,
    ),
    (
        ASSETS / "street_traffic.mp4",
        "Describe the dominant direction of vehicle movement and notable changes in traffic flow.",
        10,
    ),
)


def _photo_markdown(result: object) -> str:
    regions = "\n".join(
        f"- **R{index}: {region.label}** — {region.reason}"
        for index, region in enumerate(result.regions, start=1)  # type: ignore[attr-defined]
    )
    return (
        f"### Finding\n\n{result.answer}\n\n"  # type: ignore[attr-defined]
        f"### Selected evidence\n\n{regions or 'No zoom regions were selected.'}\n\n"
        f"*Evidence selection {result.planning_seconds:.1f}s · answer "  # type: ignore[attr-defined]
        f"{result.answering_seconds:.1f}s*"  # type: ignore[attr-defined]
    )


def _timeline_markdown(result: object) -> str:
    rows = "\n".join(
        f"| {event.time} | {event.event} | {event.evidence} |"
        for event in result.events  # type: ignore[attr-defined]
    )
    table = (
        "| Time | Event | Evidence |\n|---|---|---|\n" + rows
        if rows
        else "No structured events were returned."
    )
    return (
        f"### Finding\n\n{result.summary}\n\n### Evidence timeline\n\n{table}\n\n"  # type: ignore[attr-defined]
        f"*Storyboard analysis {result.elapsed_seconds:.1f}s*"  # type: ignore[attr-defined]
    )


def build_app(
    *,
    model: str = LATEST_QWEN_OLLAMA_ALIAS,
    ollama_host: str = "http://127.0.0.1:11434",
    context_tokens: int = 8192,
):
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Install the web UI with: uv sync --extra webapp") from exc

    runner = OllamaVLMRunner(model, host=ollama_host, context_tokens=context_tokens)
    model_lock = threading.Lock()
    output_dir = Path("artifacts/detective_lab")

    def run_photo(image_path: str | None, question: str) -> tuple[str, str, dict[str, object]]:
        if not image_path:
            raise gr.Error("Choose a photo first.")
        if not question.strip():
            raise gr.Error("Ask the detective a question.")
        with model_lock:
            result = investigate(runner, Path(image_path), question.strip(), output_dir / "photos")
        return str(result.annotated_image), _photo_markdown(result), result.to_dict()

    def run_video(
        video_path: str | None, question: str, frame_count: float
    ) -> tuple[str, str, dict[str, object]]:
        if not video_path:
            raise gr.Error("Choose a video first.")
        if not question.strip():
            raise gr.Error("Ask the timeline detective a question.")
        with model_lock:
            result = investigate_video(
                runner,
                Path(video_path),
                question.strip(),
                output_dir / "videos",
                frame_count=int(frame_count),
            )
        return str(result.storyboard), _timeline_markdown(result), result.to_dict()

    css = """
    .hero {text-align:center; padding: 1rem 0 .25rem}
    .hero h1 {font-size: 2.3rem; margin-bottom: .2rem}
    .hero p {color: var(--body-text-color-subdued); font-size: 1.05rem}
    .detective-card {border: 1px solid var(--border-color-primary); border-radius: 16px; padding: 8px}
    footer {display:none !important}
    """
    with gr.Blocks(title="Qwen Visual Detective Lab", theme=gr.themes.Soft(), css=css) as demo:
        gr.HTML(
            '<div class="hero"><h1>🔎 Qwen Visual Detective Lab</h1>'
            "<p>Follow clues in a photo or reconstruct events across a video timeline — locally.</p></div>"
        )
        gr.Markdown(
            f"**Model:** `{runner.model_id}` · Bundled examples are original or Creative Commons. "
            "Video mode samples frames into a labeled storyboard; it is not native temporal encoding."
        )
        with gr.Accordion("Sample sources and licenses", open=False):
            gr.Markdown(
                "Original workshop mystery and illustrated security clip: MIT · "
                "[real workshop](https://commons.wikimedia.org/wiki/File:Man_in_a_messy_workshop_(Unsplash).jpg): CC0 · "
                "[fruit stand](https://commons.wikimedia.org/wiki/File:Fruit_Stand_(43259059695).jpg): CC BY 2.0, Ella Olsson · "
                "[cat approaching](https://commons.wikimedia.org/wiki/File:Cat_Jumpscare.webm): CC0, Panini! · "
                "[street traffic](https://commons.wikimedia.org/wiki/File:Street_traffic.webm): CC BY 3.0, Editor. "
                "Online samples were resized or transcoded; full details are included with the assets."
            )
        with gr.Tabs():
            with gr.Tab("📷 Photo detective"):
                with gr.Row():
                    with gr.Column(scale=1, elem_classes="detective-card"):
                        photo = gr.Image(
                            value=str(PHOTO_SAMPLE), type="filepath", label="Scene to investigate"
                        )
                        photo_question = gr.Textbox(value=PHOTO_QUESTION, label="Question", lines=2)
                        photo_run = gr.Button("Find the evidence", variant="primary")
                    with gr.Column(scale=1, elem_classes="detective-card"):
                        photo_output = gr.Image(label="Evidence map")
                        photo_answer = gr.Markdown(
                            "*The finding and cited evidence will appear here.*"
                        )
                        with gr.Accordion("Raw investigation report", open=False):
                            photo_json = gr.JSON()
                gr.Examples(
                    examples=[[str(path), question] for path, question in PHOTO_EXAMPLES],
                    inputs=[photo, photo_question],
                    label="Bundled photo mysteries",
                )
                photo_run.click(
                    run_photo,
                    inputs=[photo, photo_question],
                    outputs=[photo_output, photo_answer, photo_json],
                )
            with gr.Tab("🎬 Video timeline"):
                with gr.Row():
                    with gr.Column(scale=1, elem_classes="detective-card"):
                        video = gr.Video(value=str(VIDEO_SAMPLE), label="Clip to reconstruct")
                        video_question = gr.Textbox(value=VIDEO_QUESTION, label="Question", lines=2)
                        frame_count = gr.Slider(4, 12, value=8, step=1, label="Timeline samples")
                        video_run = gr.Button("Reconstruct the timeline", variant="primary")
                    with gr.Column(scale=1, elem_classes="detective-card"):
                        storyboard = gr.Image(label="Timestamped evidence storyboard")
                        video_answer = gr.Markdown("*The event timeline will appear here.*")
                        with gr.Accordion("Raw timeline report", open=False):
                            video_json = gr.JSON()
                gr.Examples(
                    examples=[
                        [str(path), question, frame_total]
                        for path, question, frame_total in VIDEO_EXAMPLES
                    ],
                    inputs=[video, video_question, frame_count],
                    label="Bundled timeline mysteries",
                )
                video_run.click(
                    run_video,
                    inputs=[video, video_question, frame_count],
                    outputs=[storyboard, video_answer, video_json],
                )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Qwen Visual Detective Lab")
    parser.add_argument("--model", default=LATEST_QWEN_OLLAMA_ALIAS)
    parser.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    parser.add_argument("--context-tokens", type=int, default=8192)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    app = build_app(
        model=args.model,
        ollama_host=args.ollama_host,
        context_tokens=args.context_tokens,
    )
    app.queue(default_concurrency_limit=2).launch(
        server_name=args.host, server_port=args.port, share=args.share
    )


if __name__ == "__main__":
    main()
