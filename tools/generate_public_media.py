"""Build public README media from completed, inspectable detective outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PHOTO = ROOT / "artifacts/detective_lab/smoke/photos/investigation-20260826T175653Z.png"
DEFAULT_TIMELINE = ROOT / "artifacts/detective_lab/smoke/videos/timeline-20260826T175707Z.jpg"
PHOTO_REPORT = ROOT / "docs/media/photo-report.json"
VIDEO_REPORT = ROOT / "docs/media/video-report.json"
OUTPUT_DIR = ROOT / "docs/media"


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default(size=size)


def rounded_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str) -> None:
    x, y = xy
    text_box = draw.textbbox((x + 14, y + 8), text, font=font(20, bold=True))
    draw.rounded_rectangle((x, y, text_box[2] + 14, text_box[3] + 8), radius=12, fill="#172554")
    draw.text((x + 14, y + 8), text, fill="#bfdbfe", font=font(20, bold=True))


def demo_image(photo: Image.Image, timeline: Image.Image) -> Image.Image:
    report = json.loads(PHOTO_REPORT.read_text())
    canvas = Image.new("RGB", (1600, 1220), "#0b1120")
    draw = ImageDraw.Draw(canvas)
    draw.text((48, 34), "Evidence you can inspect", fill="white", font=font(54, bold=True))
    draw.text(
        (50, 98),
        "Qwen3.8 selects photo regions and cites timestamped video frames.",
        fill="#94a3b8",
        font=font(25),
    )

    photo_panel = ImageOps.fit(photo.convert("RGB"), (920, 520), Image.Resampling.LANCZOS)
    canvas.paste(photo_panel, (48, 160))
    rounded_label(draw, (66, 178), "PHOTO  •  MODEL-SELECTED REGIONS")

    draw.rounded_rectangle((992, 160, 1552, 680), radius=20, fill="#111c32")
    draw.text((1032, 200), "Finding", fill="#60a5fa", font=font(24, bold=True))
    draw.multiline_text(
        (1032, 246),
        "A cat most likely caused\nthe blue paint spill.",
        fill="white",
        font=font(38, bold=True),
        spacing=12,
    )
    y = 390
    for index, region in enumerate(report["regions"], start=1):
        draw.text(
            (1032, y),
            f"R{index}  {region['label']}",
            fill="#f8fafc",
            font=font(25, bold=True),
        )
        y += 46
    draw.text(
        (1032, 578),
        "19.2s evidence selection  •  6.9s answer",
        fill="#94a3b8",
        font=font(18),
    )

    timeline_panel = ImageOps.contain(
        timeline.convert("RGB"), (1504, 482), Image.Resampling.LANCZOS
    )
    canvas.paste(timeline_panel, (48, 718))
    rounded_label(draw, (66, 736), "VIDEO  •  TIMESTAMPED STORYBOARD")
    return canvas


def social_card(photo: Image.Image) -> Image.Image:
    canvas = Image.new("RGB", (1280, 640), "#08111f")
    draw = ImageDraw.Draw(canvas)
    visual = ImageOps.fit(
        photo.convert("RGB"),
        (730, 640),
        Image.Resampling.LANCZOS,
        centering=(0.75, 0.5),
    )
    canvas.paste(visual, (550, 0))

    draw.text((48, 56), "VLM MODEL", fill="#60a5fa", font=font(25, bold=True))
    draw.text((48, 92), "EXPERIMENT", fill="white", font=font(60, bold=True))
    draw.multiline_text(
        (48, 200),
        "Local vision-language\nreasoning with evidence\nyou can inspect.",
        fill="#cbd5e1",
        font=font(33),
        spacing=12,
    )
    draw.rounded_rectangle((48, 470, 462, 530), radius=16, fill="#172554")
    draw.text(
        (70, 486),
        "PHOTO  •  VIDEO  •  WEBCAM",
        fill="#bfdbfe",
        font=font(20, bold=True),
    )
    draw.text((48, 570), "Qwen3.8  •  Gemma 4  •  local-first", fill="#64748b", font=font(20))
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--photo", type=Path, default=DEFAULT_PHOTO)
    parser.add_argument("--timeline", type=Path, default=DEFAULT_TIMELINE)
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with Image.open(args.photo) as photo, Image.open(args.timeline) as timeline:
        demo_image(photo, timeline).save(
            OUTPUT_DIR / "detective-demo.webp", format="WEBP", quality=88, method=6
        )
        social_card(photo).save(OUTPUT_DIR / "social-card.png", optimize=True)


if __name__ == "__main__":
    main()
