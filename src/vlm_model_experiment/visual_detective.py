from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .ollama_runner import OllamaVLMRunner


@dataclass(frozen=True)
class EvidenceRegion:
    label: str
    reason: str
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class InvestigationResult:
    question: str
    answer: str
    regions: tuple[EvidenceRegion, ...]
    annotated_image: Path
    planning_seconds: float
    answering_seconds: float

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["annotated_image"] = str(self.annotated_image)
        return result


def parse_evidence_regions(response: str, *, limit: int = 2) -> tuple[EvidenceRegion, ...]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", response.strip(), flags=re.IGNORECASE)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end < start:
        return ()
    try:
        payload = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return ()
    items = payload.get("regions") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return ()
    regions: list[EvidenceRegion] = []
    for index, item in enumerate(items[:limit], start=1):
        if not isinstance(item, dict):
            continue
        raw_box = item.get("box")
        if not isinstance(raw_box, list) or len(raw_box) != 4:
            continue
        try:
            x1, y1, x2, y2 = (max(0, min(1000, int(value))) for value in raw_box)
        except (TypeError, ValueError):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        regions.append(
            EvidenceRegion(
                label=str(item.get("label") or f"R{index}")[:40],
                reason=str(item.get("reason") or "Relevant visual evidence")[:200],
                box=(x1, y1, x2, y2),
            )
        )
    return tuple(regions)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size=size)
    except OSError:
        return ImageFont.load_default(size=size)


def annotate_and_crop(
    image: Image.Image, regions: tuple[EvidenceRegion, ...]
) -> tuple[Image.Image, list[Image.Image]]:
    annotated = image.convert("RGB")
    draw = ImageDraw.Draw(annotated)
    width, height = annotated.size
    crops: list[Image.Image] = []
    colors = ("#ef4444", "#3b82f6")
    for index, region in enumerate(regions):
        x1, y1, x2, y2 = region.box
        pixel_box = (
            round(x1 * width / 1000),
            round(y1 * height / 1000),
            round(x2 * width / 1000),
            round(y2 * height / 1000),
        )
        color = colors[index % len(colors)]
        draw.rectangle(pixel_box, outline=color, width=max(3, width // 250))
        tag = f"R{index + 1}: {region.label}"
        tag_box = draw.textbbox((pixel_box[0], pixel_box[1]), tag, font=_font(20))
        draw.rectangle(tag_box, fill=color)
        draw.text((pixel_box[0], pixel_box[1]), tag, fill="white", font=_font(20))
        crops.append(image.crop(pixel_box).convert("RGB"))
    return annotated, crops


def investigate(
    runner: OllamaVLMRunner,
    image_path: Path,
    question: str,
    output_dir: Path,
) -> InvestigationResult:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    planning_prompt = f"""You are selecting evidence for a visual investigation.
Question: {question}

Return JSON only with this schema:
{{"regions":[{{"label":"short label","reason":"why it helps","box":[x1,y1,x2,y2]}}]}}
Coordinates must be integers normalized from 0 to 1000 relative to the full image.
Choose at most 2 tight, useful regions. Do not answer the question yet."""
    plan, _, planning_seconds = runner.chat([image], planning_prompt, max_new_tokens=256)
    regions = parse_evidence_regions(plan)
    annotated, crops = annotate_and_crop(image, regions)

    crop_legend = "\n".join(
        f"R{index}: {region.label} — {region.reason}"
        for index, region in enumerate(regions, start=1)
    )
    answer_prompt = f"""Answer this visual question using the supplied images.
Question: {question}

Image 1 is the full scene. Later images are zoomed evidence regions:
{crop_legend or "No zoom regions were selected; use the full scene."}

Give a concise answer, then an Evidence line citing [R1] and/or [R2] when available.
Do not claim details that are not visible."""
    answer, _, answering_seconds = runner.chat([image, *crops], answer_prompt, max_new_tokens=256)

    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    annotated_path = output_dir / f"investigation-{run_id}.png"
    annotated.save(annotated_path)
    result = InvestigationResult(
        question=question,
        answer=answer,
        regions=regions,
        annotated_image=annotated_path,
        planning_seconds=planning_seconds,
        answering_seconds=answering_seconds,
    )
    annotated_path.with_suffix(".json").write_text(json.dumps(result.to_dict(), indent=2) + "\n")
    return result
