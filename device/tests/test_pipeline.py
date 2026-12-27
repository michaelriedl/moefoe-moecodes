import csv

import cv2
import numpy as np
import pytest

from moecodes_device.pipeline import run

# The capture pipeline, the JPEG quality and the maximum gap in seconds.
OPTIONS = ("", 95, 0.1)
FPS = 30
BOX = [1.0, 2.0, 30.0, 40.0]


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), FPS, (64, 48))
    for i in range(20):
        writer.write(np.full((48, 64, 3), i * 10, np.uint8))
    writer.release()
    return path


def fake_detect(positives, n_boxes=1):
    """Return a detector that finds boxes at the given call numbers."""
    calls = []

    def detect(frame):
        index = len(calls)
        calls.append(index)
        if index in positives:
            return np.array([BOX] * n_boxes, np.float32), np.full(n_boxes, 0.9)
        return np.zeros((0, 4), np.float32), np.zeros(0)

    return detect


def read_csv(path):
    with open(str(path)) as file:
        return list(csv.DictReader(file))


def frame_names(out_dir):
    return sorted(p.name for p in (out_dir / "clip" / "frames").iterdir())


def test_run_writes_frames_and_sightings(video, tmp_path):
    out = tmp_path / "out"
    detect = fake_detect({2, 3, 4, 10}, n_boxes=2)
    rows = read_csv(run(video, out, detect, *OPTIONS))
    # One row for each box.
    assert [(r["frame"], r["sighting"]) for r in rows] == [
        ("2", "0"),
        ("2", "0"),
        ("3", "0"),
        ("3", "0"),
        ("4", "0"),
        ("4", "0"),
        ("10", "1"),
        ("10", "1"),
    ]
    assert float(rows[6]["time_s"]) == pytest.approx(10 / FPS, abs=1e-3)
    assert [float(rows[0][k]) for k in ("x1", "y1", "x2", "y2")] == BOX
    assert frame_names(out) == [
        "clip_000002.jpg",
        "clip_000003.jpg",
        "clip_000004.jpg",
        "clip_000010.jpg",
    ]


def test_run_replaces_earlier_output(video, tmp_path):
    out = tmp_path / "out"
    run(video, out, fake_detect({2}), *OPTIONS)
    run(video, out, fake_detect({7}), *OPTIONS)
    assert frame_names(out) == ["clip_000007.jpg"]


def test_run_raises_and_keeps_output_when_video_has_no_frames(video, tmp_path):
    out = tmp_path / "out"
    run(video, out, fake_detect({2}), *OPTIONS)
    empty = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(empty), cv2.VideoWriter.fourcc(*"MJPG"), FPS, (64, 48))
    writer.release()
    with pytest.raises(OSError):
        run(empty, out, fake_detect(set()), *OPTIONS)
    assert frame_names(out) == ["clip_000002.jpg"]
