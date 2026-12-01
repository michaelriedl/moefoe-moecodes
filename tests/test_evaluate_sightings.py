import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "evaluate_sightings",
    Path(__file__).parents[1] / "scripts" / "evaluate_sightings.py",
)
assert spec and spec.loader
evaluate_sightings = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate_sightings)


def test_evaluate_counts_found_frames_and_false_sightings():
    rows = [
        {"sighting": "0", "time_s": "10.0"},
        {"sighting": "0", "time_s": "11.0"},
        {"sighting": "1", "time_s": "20.0"},
    ]
    result = evaluate_sightings.evaluate(
        rows, val_times=[5.0], positive_times=[10.5, 30.0], tolerance=0.1
    )
    assert result == {"found_share": 0.5, "false_sightings": 1}
