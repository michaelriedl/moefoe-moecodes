import importlib.util
from pathlib import Path

import pytest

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


def test_main_skips_video_without_validation_frames(tmp_path, capsys):
    csv_path = tmp_path / "detections.csv"
    csv_path.write_text("video_id,sighting,frame,time_s\nnew,0,1,0.1\n")
    evaluate_sightings.main(csv_path, tmp_path / "frames", tmp_path / "videos")
    assert "new: no labeled validation frames" in capsys.readouterr().out


def test_main_raises_for_missing_source_video(tmp_path):
    images = tmp_path / "frames" / "vid" / "images"
    images.mkdir(parents=True)
    for frame in range(10):
        (images / f"vid_{frame:06d}.jpg").touch()
    csv_path = tmp_path / "detections.csv"
    csv_path.write_text("video_id,sighting,frame,time_s\nvid,0,1,0.1\n")
    with pytest.raises(FileNotFoundError, match="vid"):
        evaluate_sightings.main(csv_path, tmp_path / "frames", tmp_path / "videos")
