import csv

import cv2
import numpy as np
import pytest

from moecodes_device.read import read_video

COLUMNS = ["video_id", "sighting", "frame", "time_s", "x1", "y1", "x2", "y2", "score"]
# Box x1 of each row selects the fake reads.
READS = {
    1.0: [("J7NHGWVDG9TXJ", 0.9), ("POKEMONCOMRED", 0.95)],
    2.0: [("J7NHGWVDG9TXJ", 0.8)],
    3.0: [],
}


def fake_read_box(frame, box):
    assert frame.shape == (48, 64, 3)
    return READS[float(box[0])]


def no_qr(frame, box):
    return None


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
    # Sighting 0: two boxes with three reads; sighting 1: one box without a read.
    rows, codes = read_outputs(read_video(video_dir, fake_read_box, no_qr))
    assert [r["code"] for r in rows] == ["POK-EMON-COM-RED", "J7N-HGWV-DG9-TXJ", ""]
    assert rows[2]["code_confidence"] == "0.0000"
    assert [(c["sighting"], c["code"], c["reads"]) for c in codes] == [
        ("0", "J7N-HGWV-DG9-TXJ", "3"),
        ("1", "", "0"),
    ]


def test_a_second_read_replaces_the_code_columns(video_dir):
    read_video(video_dir, fake_read_box, no_qr)
    read_video(video_dir, fake_read_box, no_qr)
    assert header(video_dir / "detections.csv").count("code") == 1


def test_a_video_without_boxes_gives_an_empty_codes_file(empty_video_dir):
    assert read_outputs(read_video(empty_video_dir, fake_read_box, no_qr))[1] == []


def test_a_qr_code_gives_the_code_of_its_box_and_sighting(video_dir):
    def read_qr(frame, box):
        return "KDWKH26Q6YTWC" if box[0] == 2.0 else None

    def read_box(frame, box):
        assert box[0] != 2.0, "A box with a QR code needs no text read."
        return fake_read_box(frame, box)

    rows, codes = read_outputs(read_video(video_dir, read_box, read_qr))
    assert (rows[1]["code"], rows[1]["code_confidence"]) == (
        "KDW-KH26-Q6Y-TWC",
        "1.0000",
    )
    assert [(c["code"], c["confidence"], c["reads"]) for c in codes][0] == (
        "KDW-KH26-Q6Y-TWC",
        "1.0000",
        "1",
    )
