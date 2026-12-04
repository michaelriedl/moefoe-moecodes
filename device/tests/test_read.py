import csv

import cv2
import numpy as np
import pytest

from moecodes_device.read import read_video

COLUMNS = ["video_id", "sighting", "frame", "time_s", "x1", "y1", "x2", "y2", "score"]
# Box x1 of each row selects the fake read.
READS = {
    1.0: ("J7NHGWVDG9TXJ", np.full(13, 0.9)),
    2.0: ("J7NHGWVDG9TXJ", np.full(13, 0.8)),
    3.0: ("J7N", np.full(3, 0.9)),
}


def fake_read_box(frame, box):
    assert frame.shape == (48, 64, 3)
    return READS[float(box[0])]


def write_video_dir(path, rows):
    (path / "frames").mkdir(parents=True)
    with open(str(path / "detections.csv"), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for sighting, frame, x1 in rows:
            writer.writerow(["vid", sighting, frame, "0.0", x1, 1, 30, 40, "0.9"])
            name = f"vid_{frame:06d}.jpg"
            cv2.imwrite(str(path / "frames" / name), np.zeros((48, 64, 3), np.uint8))
    return path


@pytest.fixture
def video_dir(tmp_path):
    return write_video_dir(tmp_path / "vid", [(0, 0, 1.0), (0, 1, 2.0), (1, 5, 3.0)])


@pytest.fixture
def empty_video_dir(tmp_path):
    return write_video_dir(tmp_path / "vid", [])


def read_csv(path):
    with open(str(path)) as file:
        return list(csv.DictReader(file))


def read_outputs(codes_path):
    return read_csv(codes_path.parent / "detections.csv"), read_csv(codes_path)


def header(path):
    with open(str(path)) as file:
        return next(csv.reader(file))


def test_read_video_adds_the_reads_and_votes_each_sighting(video_dir):
    # Sighting 0: two boxes read as the code; sighting 1: one box read as "J7N".
    rows, codes = read_outputs(read_video(video_dir, fake_read_box))
    assert [r["code"] for r in rows] == ["J7N-HGWV-DG9-TXJ", "J7N-HGWV-DG9-TXJ", "J7N"]
    assert rows[2]["code_confidence"] == "0.0000"
    assert [(c["sighting"], c["code"], c["reads"]) for c in codes] == [
        ("0", "J7N-HGWV-DG9-TXJ", "2"),
        ("1", "", "0"),
    ]


def test_a_second_read_replaces_the_code_columns(video_dir):
    read_video(video_dir, fake_read_box)
    read_video(video_dir, fake_read_box)
    assert header(video_dir / "detections.csv").count("code") == 1


def test_a_video_without_boxes_gives_an_empty_codes_file(empty_video_dir):
    assert read_outputs(read_video(empty_video_dir, fake_read_box))[1] == []
