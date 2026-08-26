"""Generate the small, deterministic video bundled with the detective playground."""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "src/vlm_model_experiment/assets/detective/studio_security.mp4"
POSTER = ROOT / "src/vlm_model_experiment/assets/detective/studio_security_poster.png"
WIDTH, HEIGHT, FPS, DURATION = 960, 540, 12, 10


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def person(draw: ImageDraw.ImageDraw, x: float, y: float, carrying: bool) -> None:
    skin, red, navy = "#c98f65", "#dc3f4f", "#243249"
    draw.ellipse((x - 18, y - 92, x + 18, y - 56), fill=skin, outline="#172033", width=3)
    draw.rounded_rectangle(
        (x - 28, y - 57, x + 28, y + 22), 12, fill=red, outline="#172033", width=3
    )
    draw.line((x - 13, y + 20, x - 19, y + 75), fill=navy, width=13)
    draw.line((x + 13, y + 20, x + 19, y + 75), fill=navy, width=13)
    if carrying:
        draw.line((x - 24, y - 25, x - 52, y + 5), fill=skin, width=11)
        draw.line((x + 24, y - 25, x + 52, y + 5), fill=skin, width=11)


def cat(draw: ImageDraw.ImageDraw, x: float, y: float) -> None:
    orange, dark = "#e98b2a", "#54331f"
    draw.ellipse((x - 42, y - 28, x + 38, y + 24), fill=orange, outline=dark, width=3)
    draw.ellipse((x + 20, y - 48, x + 62, y - 7), fill=orange, outline=dark, width=3)
    draw.polygon([(x + 25, y - 43), (x + 30, y - 65), (x + 42, y - 47)], fill=orange)
    draw.polygon([(x + 46, y - 47), (x + 57, y - 65), (x + 59, y - 39)], fill=orange)
    draw.arc((x - 75, y - 55, x - 23, y + 15), 70, 285, fill=dark, width=8)
    draw.ellipse((x + 47, y - 34, x + 52, y - 29), fill="#172033")


def frame_at(t: float) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), "#d7e3e8")
    draw = ImageDraw.Draw(image)

    # A clean, readable studio layout.
    draw.rectangle((0, 360, WIDTH, HEIGHT), fill="#b6a182")
    draw.rectangle((45, 70, 325, 320), fill="#5a6675", outline="#172033", width=5)
    for shelf_y in (145, 230, 315):
        draw.rectangle((55, shelf_y, 315, shelf_y + 12), fill="#2f3947")
    draw.rectangle((480, 245, 825, 285), fill="#855f42", outline="#172033", width=5)
    draw.rectangle((500, 285, 520, 430), fill="#5f432f")
    draw.rectangle((785, 285, 805, 430), fill="#5f432f")
    draw.rectangle((850, 90, 958, 360), fill="#394757", outline="#172033", width=5)
    draw.text((860, 110), "EXIT", fill="#dce8eb", font=font(22))

    # Parcel moves from desk to the center shelf between 2.5 and 5 seconds.
    if t < 2.5:
        parcel_x, parcel_y = 610.0, 205.0
    elif t < 5.0:
        p = (t - 2.5) / 2.5
        parcel_x = 610 - 405 * p
        parcel_y = 205 - 18 * math.sin(math.pi * p)
    else:
        parcel_x, parcel_y = 205.0, 190.0
    draw.rounded_rectangle(
        (parcel_x - 48, parcel_y - 28, parcel_x + 48, parcel_y + 28),
        6,
        fill="#f2c84b",
        outline="#6b4d13",
        width=4,
    )
    draw.line((parcel_x, parcel_y - 28, parcel_x, parcel_y + 28), fill="#aa7c23", width=4)

    # A red-jacketed visitor enters, carries the parcel, then leaves.
    if 1.2 <= t <= 6.3:
        if t < 2.5:
            x = 900 - (t - 1.2) / 1.3 * 275
        elif t < 5.0:
            x = 625 - (t - 2.5) / 2.5 * 380
        else:
            x = 245 + (t - 5.0) / 1.3 * 680
        person(draw, x, 355, carrying=2.5 <= t < 5.0)

    # The mug is upright, tips when the cat reaches it, then lands on the floor.
    if t < 8.5:
        mug_x, mug_y, angle = 740, 219, 0
    elif t < 9.2:
        p = (t - 8.5) / 0.7
        mug_x, mug_y, angle = 740 + 35 * p, 219 + 130 * p, -75 * p
    else:
        mug_x, mug_y, angle = 775, 349, -75
    mug = Image.new("RGBA", (90, 90), (0, 0, 0, 0))
    mug_draw = ImageDraw.Draw(mug)
    mug_draw.rounded_rectangle((22, 20, 64, 70), 7, fill="#3b82d0", outline="#163c68", width=4)
    mug_draw.arc((55, 29, 83, 61), -80, 80, fill="#163c68", width=6)
    mug = mug.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)
    image.paste(mug, (round(mug_x - 45), round(mug_y - 45)), mug)

    if 6.8 <= t <= 10.5:
        if t < 8.4:
            x = 910 - (t - 6.8) / 1.6 * 220
            y = 430
        elif t < 9.0:
            x = 690 + (t - 8.4) / 0.6 * 55
            y = 258
        else:
            x = 745 + (t - 9.0) / 1.5 * 185
            y = 430
        cat(draw, x, y)

    # Security-camera chrome and timestamp make frame order explicit to the VLM.
    draw.rectangle((0, 0, WIDTH, 48), fill="#172033")
    draw.ellipse((18, 14, 36, 32), fill="#ef4444")
    draw.text((46, 10), "CAM 03  •  CREATIVE STUDIO", fill="white", font=font(22))
    timestamp = f"00:{t:04.1f}"
    draw.text((WIDTH - 142, 10), timestamp, fill="#c7f9d4", font=font(22))
    return image


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="detective-video-") as temp:
        frame_dir = Path(temp)
        for index in range(DURATION * FPS):
            frame_at(index / FPS).save(frame_dir / f"frame-{index:04d}.png")
        frame_at(8.8).save(POSTER)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(FPS),
                "-i",
                str(frame_dir / "frame-%04d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(OUTPUT),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
