import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "review_codes", Path(__file__).parents[1] / "scripts" / "review_codes.py"
)
assert spec and spec.loader
review_codes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review_codes)

CODES = (
    "video_id,sighting,kind,code,proposal,proposal_score\n"
    "v,0,unreadable,,,0.0\n"
    "v,1,code,ABC-DEFG-HIJ-KLM,ABC-DEFG-HIJ-KLM,1.5\n"
)


def test_save_answer_marks_the_sighting_checked(tmp_path):
    path = tmp_path / "proposed_codes.csv"
    path.write_text(CODES)
    review_codes.save_answer(path, 0, "code", "J4J-RNBW-KZ7-MT9")
    rows = review_codes.load_rows(path)
    assert rows[0] == {
        "video_id": "v",
        "sighting": "0",
        "kind": "code",
        "code": "J4J-RNBW-KZ7-MT9",
        "proposal": "",
        "proposal_score": "0.0",
        "checked": "true",
    }
    assert rows[1]["code"] == "ABC-DEFG-HIJ-KLM"
    assert rows[1]["checked"] == "false"


def test_save_answer_refuses_a_bad_code_and_keeps_the_file(tmp_path):
    path = tmp_path / "proposed_codes.csv"
    path.write_text(CODES)
    with pytest.raises(ValueError):
        review_codes.save_answer(path, 0, "code", "J4J-RNBW")
    assert path.read_text() == CODES


def test_card_crop_clips_the_box_to_the_frame():
    frame = np.zeros((720, 1280, 3), np.uint8)
    crop = review_codes.card_crop(frame, (1200.0, -20.0, 1400.0, 100.0))
    assert crop.shape == (100, 80, 3)
