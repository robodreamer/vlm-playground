from __future__ import annotations

import json
import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .ollama_runner import OllamaVLMRunner


@dataclass(frozen=True)
class TimelineEvent:
    time: str
    event: str
    evidence: str


@dataclass(frozen=True)
class TimelineResult:
    question: str
    summary: str
    events: tuple[TimelineEvent, ...]
    storyboard: Path
    elapsed_seconds: float

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["storyboard"] = str(self.storyboard)
        return result


def parse_timeline(response: str, *, limit: int = 8) -> tuple[str, tuple[TimelineEvent, ...]]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", response.strip(), flags=re.IGNORECASE)
    if cleaned.startswith("{") and cleaned.endswith("]"):
        # Models occasionally complete the events array but omit the final root brace.
        cleaned += "}"
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end < start:
        return response.strip(), ()
    try:
        payload = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return response.strip(), ()
    if not isinstance(payload, dict):
        return response.strip(), ()
    summary = str(payload.get("summary") or "Timeline analysis complete.")[:1000]
    items = payload.get("events")
    if not isinstance(items, list):
        return summary, ()
    events: list[TimelineEvent] = []
    for item in items[:limit]:
        if not isinstance(item, dict):
            continue
        event = str(item.get("event") or "").strip()
        if not event:
            continue
        events.append(
            TimelineEvent(
                time=str(item.get("time") or "unknown")[:20],
                event=event[:400],
                evidence=str(item.get("evidence") or "")[:100],
            )
        )
    return summary, tuple(events)


def video_duration(video_path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(result.stdout.strip())


def sample_video(video_path: Path, frame_count: int = 8) -> list[tuple[float, Image.Image]]:
    if not 3 <= frame_count <= 12:
        raise ValueError("frame_count must be between 3 and 12")
    duration = video_duration(video_path)
    # Avoid seeking beyond the final encoded frame: container duration is commonly a
    # fraction longer than its last presentation timestamp.
    final_timestamp = max(0.0, duration - min(0.2, duration / 20))
    timestamps = [final_timestamp * index / (frame_count - 1) for index in range(frame_count)]
    frames: list[tuple[float, Image.Image]] = []
    with tempfile.TemporaryDirectory(prefix="vlm-frames-") as temp:
        temp_dir = Path(temp)
        for index, timestamp in enumerate(timestamps):
            output = temp_dir / f"frame-{index:02d}.png"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{timestamp:.3f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    str(output),
                ],
                check=True,
            )
            with Image.open(output) as image:
                frames.append((timestamp, image.convert("RGB")))
    return frames


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def build_storyboard(frames: list[tuple[float, Image.Image]], columns: int = 4) -> Image.Image:
    if not frames:
        raise ValueError("At least one frame is required")
    cell_width, cell_height, label_height = 480, 270, 38
    rows = (len(frames) + columns - 1) // columns
    board = Image.new("RGB", (columns * cell_width, rows * (cell_height + label_height)), "#111827")
    draw = ImageDraw.Draw(board)
    for index, (timestamp, frame) in enumerate(frames):
        x = (index % columns) * cell_width
        y = (index // columns) * (cell_height + label_height)
        tile = frame.copy()
        tile.thumbnail((cell_width, cell_height), Image.Resampling.LANCZOS)
        board.paste(tile, (x + (cell_width - tile.width) // 2, y))
        minutes, seconds = divmod(timestamp, 60)
        label = f"F{index + 1}  •  {int(minutes):02d}:{seconds:04.1f}"
        draw.text((x + 12, y + cell_height + 5), label, fill="white", font=_font(22))
    return board


def investigate_video(
    runner: OllamaVLMRunner,
    video_path: Path,
    question: str,
    output_dir: Path,
    *,
    frame_count: int = 8,
) -> TimelineResult:
    frames = sample_video(video_path, frame_count)
    storyboard = build_storyboard(frames)
    prompt = f"""You are a video timeline detective. This single storyboard contains ordered
video frames labeled F1, F2, and so on, each with a timestamp.

Question: {question}

Compare frames carefully. Return JSON only:
{{"summary":"direct answer to the question","events":[{{"time":"timestamp or range","event":"what visibly happened","evidence":"frame labels such as F3-F5"}}]}}
Include only relevant, visibly supported events in chronological order. Do not invent activity between sampled frames."""
    response, _, elapsed = runner.chat([storyboard], prompt, max_new_tokens=400)
    summary, events = parse_timeline(response)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    storyboard_path = output_dir / f"timeline-{run_id}.jpg"
    storyboard.save(storyboard_path, quality=90)
    result = TimelineResult(question, summary, events, storyboard_path, elapsed)
    storyboard_path.with_suffix(".json").write_text(json.dumps(result.to_dict(), indent=2) + "\n")
    return result
