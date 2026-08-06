from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    prompt: str
    image_path: Path
    expected_terms: tuple[str, ...] = ()
    expected_number: int | None = None


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    variant = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(variant, size=size)
    except OSError:
        return ImageFont.load_default(size=size)


def _make_ocr(path: Path) -> None:
    image = Image.new("RGB", (896, 576), "#f8f5ee")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((55, 45, 841, 531), radius=18, fill="white", outline="#222222", width=4)
    draw.text((100, 90), "INVOICE", fill="#172554", font=_font(68, bold=True))
    draw.line((100, 180, 796, 180), fill="#94a3b8", width=3)
    draw.text((100, 225), "REFERENCE: QWEN-314", fill="#111827", font=_font(42))
    draw.text((100, 310), "TOTAL: $42.75", fill="#111827", font=_font(52, bold=True))
    draw.text((100, 420), "STATUS: PAID", fill="#166534", font=_font(42, bold=True))
    image.save(path)


def _make_counting(path: Path) -> None:
    image = Image.new("RGB", (768, 512), "white")
    draw = ImageDraw.Draw(image)
    red = "#dc2626"
    blue = "#2563eb"
    for box in ((80, 80, 190, 190), (330, 65, 440, 175), (555, 300, 665, 410)):
        draw.rectangle(box, fill=red, outline="#7f1d1d", width=5)
    draw.ellipse((105, 310, 225, 430), fill=blue, outline="#1e3a8a", width=5)
    draw.polygon(((450, 275), (510, 390), (390, 390)), fill="#16a34a")
    image.save(path)


def _make_chart(path: Path) -> None:
    image = Image.new("RGB", (896, 576), "white")
    draw = ImageDraw.Draw(image)
    draw.text((225, 25), "QUARTERLY UNITS", fill="#111827", font=_font(42, bold=True))
    draw.line((110, 475, 820, 475), fill="#111827", width=4)
    draw.line((110, 100, 110, 475), fill="#111827", width=4)
    bars = (
        (170, 325, 310, 475, "#60a5fa", "ALPHA", "20"),
        (385, 100, 525, 475, "#f97316", "BETA", "50"),
        (600, 250, 740, 475, "#22c55e", "GAMMA", "30"),
    )
    for left, top, right, bottom, color, label, value in bars:
        draw.rectangle((left, top, right, bottom), fill=color, outline="#1f2937", width=3)
        value_box = draw.textbbox((0, 0), value, font=_font(34, bold=True))
        value_width = value_box[2] - value_box[0]
        draw.text(
            ((left + right - value_width) / 2, top - 48),
            value,
            fill="#111827",
            font=_font(34, bold=True),
        )
        label_box = draw.textbbox((0, 0), label, font=_font(26, bold=True))
        label_width = label_box[2] - label_box[0]
        draw.text(
            ((left + right - label_width) / 2, 492),
            label,
            fill="#111827",
            font=_font(26, bold=True),
        )
    image.save(path)


def create_cases(output_dir: Path) -> dict[str, BenchmarkCase]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "ocr": output_dir / "ocr_invoice.png",
        "counting": output_dir / "counting_shapes.png",
        "chart": output_dir / "bar_chart.png",
    }
    _make_ocr(paths["ocr"])
    _make_counting(paths["counting"])
    _make_chart(paths["chart"])
    return {
        "ocr": BenchmarkCase(
            name="ocr",
            prompt=(
                "Read the invoice. Reply with exactly the reference code, total, and status "
                "on one line."
            ),
            image_path=paths["ocr"],
            expected_terms=("qwen-314", "42.75", "paid"),
        ),
        "counting": BenchmarkCase(
            name="counting",
            prompt="How many red squares are in the image? Reply with only the number.",
            image_path=paths["counting"],
            expected_number=3,
        ),
        "chart": BenchmarkCase(
            name="chart",
            prompt="Which category has the tallest bar, and what is its value? Answer briefly.",
            image_path=paths["chart"],
            expected_terms=("beta", "50"),
        ),
    }
