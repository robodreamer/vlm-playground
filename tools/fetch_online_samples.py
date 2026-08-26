"""Fetch and normalize the Creative Commons media used by the detective lab."""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "src/vlm_model_experiment/assets/detective"
USER_AGENT = "vlm-model-experiment/0.6 (local sample asset fetcher)"


@dataclass(frozen=True)
class Sample:
    url: str
    sha1: str
    output_name: str
    kind: str


SAMPLES = (
    Sample(
        "https://upload.wikimedia.org/wikipedia/commons/e/ea/Man_in_a_messy_workshop_%28Unsplash%29.jpg",
        "a56c36fe8eec0238adcad6f813996ed485370d1f",
        "real_workshop.jpg",
        "image",
    ),
    Sample(
        "https://upload.wikimedia.org/wikipedia/commons/e/e5/Fruit_Stand_%2843259059695%29.jpg",
        "1e07ddb95b6c43b6170d873f0cf1d02c16b841d8",
        "fruit_stand.jpg",
        "image",
    ),
    Sample(
        "https://upload.wikimedia.org/wikipedia/commons/0/07/Cat_Jumpscare.webm",
        "19d717cf2ddc201522e762631a65eb11bd26ea5d",
        "cat_approach.mp4",
        "video",
    ),
    Sample(
        "https://upload.wikimedia.org/wikipedia/commons/7/70/Street_traffic.webm",
        "7f916030f14d84a65aa92077339f472897915fef",
        "street_traffic.mp4",
        "video",
    ),
)


def download(sample: Sample, destination: Path) -> None:
    request = urllib.request.Request(sample.url, headers={"User-Agent": USER_AGENT})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                destination.write_bytes(response.read())
            break
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == 3:
                raise
            retry_after = int(exc.headers.get("Retry-After", 5 * 2**attempt))
            time.sleep(min(retry_after, 30))
    digest = hashlib.sha1(destination.read_bytes(), usedforsecurity=False).hexdigest()
    if digest != sample.sha1:
        raise RuntimeError(f"Checksum mismatch for {sample.url}: got {digest}")


def normalize_image(source: Path, destination: Path) -> None:
    with Image.open(source) as image:
        normalized = ImageOps.exif_transpose(image).convert("RGB")
        normalized.thumbnail((1600, 1200), Image.Resampling.LANCZOS)
        normalized.save(destination, quality=88, optimize=True)


def normalize_video(source: Path, destination: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-vf",
            "scale=960:-2:flags=lanczos",
            "-c:v",
            "libx264",
            "-crf",
            "25",
            "-preset",
            "medium",
            "-an",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(destination),
        ],
        check=True,
    )


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vlm-online-samples-") as temp:
        temp_dir = Path(temp)
        for index, sample in enumerate(SAMPLES):
            destination = OUTPUT / sample.output_name
            if destination.exists():
                print(f"Keeping existing {destination.relative_to(ROOT)}")
                continue
            source = temp_dir / f"source-{index}{Path(sample.url).suffix}"
            print(f"Fetching {sample.output_name}...")
            download(sample, source)
            if sample.kind == "image":
                normalize_image(source, destination)
            else:
                normalize_video(source, destination)
            print(f"Wrote {destination.relative_to(ROOT)} ({destination.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
