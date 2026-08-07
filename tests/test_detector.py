from PIL import Image

from vlm_model_experiment.detector import (
    Detection,
    annotate_frame,
    build_heatmap,
    render_object_panel,
)


def test_detection_visuals_preserve_frame_size() -> None:
    frame = Image.new("RGB", (640, 360), "white")
    detections = (
        Detection("person", 0.97, (40, 30, 240, 340)),
        Detection("cup", 0.82, (300, 120, 390, 280)),
    )

    annotated = annotate_frame(frame, detections)
    heatmap = build_heatmap(frame.size, detections)

    assert annotated.size == frame.size
    assert annotated.getpixel((40, 30)) != frame.getpixel((40, 30))
    assert annotated.getpixel((10, 350)) == frame.getpixel((10, 350))
    assert heatmap.size == (288, 180)


def test_object_panel_summarizes_labels() -> None:
    detections = (
        Detection("person", 0.97, (0, 0, 10, 10)),
        Detection("book", 0.80, (10, 10, 20, 20)),
        Detection("book", 0.70, (20, 20, 30, 30)),
    )

    panel = render_object_panel(detections)

    assert '<div class="object-total">3</div>' in panel
    assert "person" in panel
    assert "book" in panel
    assert "<b>2</b>" in panel
