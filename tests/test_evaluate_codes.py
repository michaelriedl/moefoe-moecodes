import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "evaluate_codes",
    Path(__file__).parents[1] / "scripts" / "evaluate_codes.py",
)
assert spec and spec.loader
evaluate_codes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate_codes)


def _rows(sighting: int, frames: range) -> list[dict[str, str]]:
    return [{"sighting": str(sighting), "frame": str(f)} for f in frames]


def test_evaluate_matches_sightings_by_shared_frames():
    # Checked sighting 4 (frames 100-110) matches output sighting 2 (frames 102-112).
    # Output sighting 3 (frames 300-305) shares no frame.
    checked_rows = _rows(4, range(100, 111))
    output_rows = _rows(2, range(102, 113)) + _rows(3, range(300, 306))
    checked_codes = [
        {"sighting": "4", "kind": "code", "code": "J7N-HGWV-DG9-TXJ"},
        {"sighting": "7", "kind": "no_card", "code": ""},
    ]
    checked_rows += _rows(7, range(300, 302))
    output_codes = [
        {"sighting": "2", "code": "J7N-HGWV-DG8-TXJ", "confidence": "0.5"},
        {"sighting": "3", "code": "AAA-AAAA-AAA-AAA", "confidence": "0.9"},
    ]
    result = evaluate_codes.evaluate(
        output_rows, output_codes, checked_rows, checked_codes
    )
    assert result["exact_share"] == 0.0
    assert result["char_share"] == pytest.approx(12 / 13)
    assert result["wrong_confidence"] == pytest.approx(0.5)
    # Checked sighting 7 has no card, but output sighting 3 gives a code.
    assert result["false_codes"] == 1


def test_evaluate_scores_a_read_on_a_partial_sighting_by_the_visible_characters():
    checked_rows = (
        _rows(1, range(0, 5)) + _rows(2, range(10, 15)) + _rows(3, range(20, 25))
    )
    checked_codes = [
        {"sighting": "1", "kind": "partial", "code": "J7N-HGWV-DG9-TX?"},
        {"sighting": "2", "kind": "partial", "code": "J7N-HGWV-DG9-TX?"},
        {"sighting": "3", "kind": "partial", "code": "J7N-HGWV-DG9-TX?"},
    ]
    output_codes = [
        {"sighting": "1", "code": "J7N-HGWV-DG9-TXJ", "confidence": "0.9"},
        {"sighting": "2", "code": "J7N-HGWV-DG9-TAJ", "confidence": "0.9"},
        {"sighting": "3", "code": "J7N-HGWV-DG9-T??", "confidence": "0.9"},
    ]
    result = evaluate_codes.evaluate(
        checked_rows, output_codes, checked_rows, checked_codes
    )
    assert (result["partial"], result["partial_matches"]) == (3, 2)
    assert result["false_codes"] == 1
