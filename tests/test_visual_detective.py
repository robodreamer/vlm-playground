import json

from PIL import Image

from vlm_model_experiment.visual_detective import annotate_and_crop, parse_evidence_regions


def test_parse_evidence_regions_accepts_fenced_json_and_clamps_boxes() -> None:
    response = """```json
    {"regions": [
      {"label": "receipt total", "reason": "contains the amount", "box": [-5, 200, 1100, 700]},
      {"label": "status", "reason": "contains payment state", "box": [100, 700, 900, 950]}
    ]}
    ```"""

    regions = parse_evidence_regions(response)

    assert len(regions) == 2
    assert regions[0].box == (0, 200, 1000, 700)
    assert regions[1].label == "status"


def test_parse_evidence_regions_rejects_invalid_payloads() -> None:
    assert parse_evidence_regions("not json") == ()
    assert parse_evidence_regions(json.dumps({"regions": [{"box": [10, 10, 5, 5]}]})) == ()


def test_annotate_and_crop_uses_normalized_coordinates() -> None:
    image = Image.new("RGB", (1000, 500), "white")
    regions = parse_evidence_regions(
        json.dumps(
            {"regions": [{"label": "middle", "reason": "test", "box": [250, 200, 750, 800]}]}
        )
    )

    annotated, crops = annotate_and_crop(image, regions)

    assert annotated.size == image.size
    assert len(crops) == 1
    assert crops[0].size == (500, 300)
