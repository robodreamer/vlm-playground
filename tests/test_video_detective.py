from PIL import Image

from vlm_model_experiment.video_detective import build_storyboard, parse_timeline


def test_parse_timeline_accepts_fenced_json() -> None:
    response = """```json
    {"summary":"The parcel moved.","events":[
      {"time":"3.0-5.0s","event":"A visitor moved it.","evidence":"F3-F5"}
    ]}
    ```"""

    summary, events = parse_timeline(response)

    assert summary == "The parcel moved."
    assert len(events) == 1
    assert events[0].evidence == "F3-F5"


def test_parse_timeline_preserves_unstructured_response_as_summary() -> None:
    summary, events = parse_timeline("No visible change.")

    assert summary == "No visible change."
    assert events == ()


def test_parse_timeline_repairs_missing_root_brace() -> None:
    response = """```json
    {"summary":"The cat approached.","events":[
      {"time":"7.2s","event":"The cat filled the frame.","evidence":"F6"}
    ]
    ```"""

    summary, events = parse_timeline(response)

    assert summary == "The cat approached."
    assert events[0].evidence == "F6"


def test_build_storyboard_labels_each_frame() -> None:
    frames = [(0.0, Image.new("RGB", (160, 90), "red")), (1.5, Image.new("RGB", (160, 90), "blue"))]

    board = build_storyboard(frames, columns=2)

    assert board.size == (960, 308)
