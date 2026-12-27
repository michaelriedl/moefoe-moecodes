import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "propose_codes", Path(__file__).parents[1] / "scripts" / "propose_codes.py"
)
assert spec and spec.loader
propose_codes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(propose_codes)


def test_a_sighting_without_a_code_is_unreadable():
    codes = [
        {
            "video_id": "v",
            "sighting": "0",
            "code": "J7N-HGWV-DG9-TXJ",
            "confidence": "0.9",
        },
        {"video_id": "v", "sighting": "1", "code": "", "confidence": "0.0"},
        {
            "video_id": "v",
            "sighting": "2",
            "code": "J7N-HGWV-DG9-T??",
            "confidence": "0.8",
        },
    ]
    rows = propose_codes.propose(codes)
    assert [(r["kind"], r["code"], r["proposal_score"]) for r in rows] == [
        ("code", "J7N-HGWV-DG9-TXJ", "0.9"),
        ("unreadable", "", "0.0"),
        ("partial", "J7N-HGWV-DG9-T??", "0.8"),
    ]


def test_main_keeps_an_existing_proposal_file(tmp_path):
    (tmp_path / "proposed_codes.csv").write_text("checked\n")
    with pytest.raises(FileExistsError):
        propose_codes.main(tmp_path)
    assert (tmp_path / "proposed_codes.csv").read_text() == "checked\n"
