from __future__ import annotations

import gc
import html
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw, ImageFont

if TYPE_CHECKING:
    from typing import Any


BOX_COLORS = (
    "#f15a3a",
    "#36c9b5",
    "#d8ef45",
    "#f0a43a",
    "#8c7cf0",
    "#47b5ff",
)


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class DetectorResult:
    detections: tuple[Detection, ...]
    elapsed_seconds: float


def _label_color(label: str) -> str:
    return BOX_COLORS[sum(label.encode("utf-8")) % len(BOX_COLORS)]


def annotate_frame(
    image: Image.Image,
    detections: tuple[Detection, ...],
) -> Image.Image:
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated, "RGBA")
    width = annotated.width
    line_width = max(2, width // 500)
    label_font = ImageFont.load_default(size=max(12, width // 90))

    for detection in detections:
        x1, y1, x2, y2 = detection.xyxy
        color = _label_color(detection.label)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        label = f"{detection.label.upper()}  {detection.confidence:.0%}"
        bounds = draw.textbbox((0, 0), label, font=label_font)
        label_width = bounds[2] - bounds[0] + 12
        label_height = bounds[3] - bounds[1] + 8
        label_y = max(0, y1 - label_height)
        draw.rectangle((x1, label_y, x1 + label_width, label_y + label_height), fill=color)
        draw.text((x1 + 6, label_y + 3), label, font=label_font, fill="#101010")

    return annotated


def build_heatmap(
    image_size: tuple[int, int],
    detections: tuple[Detection, ...],
    grid_size: tuple[int, int] = (16, 10),
) -> Image.Image:
    columns, rows = grid_size
    source_width, source_height = image_size
    cell_size = 18
    gap = 2
    heatmap = Image.new("RGB", (columns * cell_size, rows * cell_size), "#11110f")
    draw = ImageDraw.Draw(heatmap)
    counts = [[0 for _ in range(columns)] for _ in range(rows)]

    for detection in detections:
        x1, y1, x2, y2 = detection.xyxy
        center_x = min(columns - 1, max(0, int(((x1 + x2) / 2) / source_width * columns)))
        center_y = min(rows - 1, max(0, int(((y1 + y2) / 2) / source_height * rows)))
        counts[center_y][center_x] += 1

    maximum = max((value for row in counts for value in row), default=0)
    for row in range(rows):
        for column in range(columns):
            value = counts[row][column]
            if value == 0:
                color = "#24231f"
            else:
                intensity = value / maximum
                red = int(226 + 29 * intensity)
                green = int(214 - 132 * intensity)
                blue = int(67 - 35 * intensity)
                color = (red, green, blue)
            left = column * cell_size + gap
            top = row * cell_size + gap
            draw.rectangle(
                (left, top, (column + 1) * cell_size - gap, (row + 1) * cell_size - gap),
                fill=color,
            )
    return heatmap


def render_object_panel(detections: tuple[Detection, ...]) -> str:
    counts = Counter(detection.label for detection in detections)
    rows = "".join(
        (
            '<div class="object-row">'
            f'<span>{html.escape(label)}</span><b>{count}</b>'
            "</div>"
        )
        for label, count in counts.most_common(8)
    )
    empty = '<div class="object-empty">No objects above threshold</div>'
    return (
        '<section class="object-panel">'
        '<div class="eyebrow">OBJECTS</div>'
        f'<div class="object-total">{len(detections)}</div>'
        f"{rows or empty}"
        "</section>"
    )


class RFDETRDetector:
    def __init__(self) -> None:
        self.model: Any | None = None
        self.load_seconds = 0.0
        self._lock = threading.Lock()

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from rfdetr import RFDETRNano

        started = time.perf_counter()
        model = RFDETRNano()
        model.inference(
            compile=False,
            dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        self.model = model
        self.load_seconds = time.perf_counter() - started

    def predict(
        self,
        image: Image.Image,
        threshold: float,
        labels: str = "",
    ) -> DetectorResult:
        self.load()
        allowed = {label.strip().casefold() for label in labels.split(",") if label.strip()}
        started = time.perf_counter()
        with self._lock:
            raw = self.model.predict(
                image.convert("RGB"),
                threshold=threshold,
                include_source_image=False,
            )
        elapsed = time.perf_counter() - started
        names = raw.data.get("class_name", ())
        records = []
        for bounds, confidence, name in zip(raw.xyxy, raw.confidence, names, strict=True):
            label = str(name)
            if allowed and label.casefold() not in allowed:
                continue
            records.append(
                Detection(
                    label=label,
                    confidence=float(confidence),
                    xyxy=tuple(float(value) for value in bounds),
                )
            )
        return DetectorResult(tuple(records), elapsed)

    def unload(self) -> None:
        self.model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
