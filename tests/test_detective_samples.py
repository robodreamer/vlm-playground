from vlm_model_experiment.detective_app import PHOTO_EXAMPLES, VIDEO_EXAMPLES


def test_bundled_detective_examples_exist() -> None:
    assert len(PHOTO_EXAMPLES) == 3
    assert len(VIDEO_EXAMPLES) == 3
    for path, question in PHOTO_EXAMPLES:
        assert path.is_file()
        assert question
    for path, question, frame_count in VIDEO_EXAMPLES:
        assert path.is_file()
        assert question
        assert 4 <= frame_count <= 12
