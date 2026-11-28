import zipfile

import pytest
import torch

from moecodes.prelabel import export_cvat, to_yolo_lines


def test_to_yolo_lines_normalizes_boxes():
    prediction = {
        "boxes": torch.tensor([[80.0, 30.0, 120.0, 70.0]]),
        "labels": torch.tensor([1]),
    }

    (line,) = to_yolo_lines(prediction, width=200, height=100)

    values = line.split()
    assert values[0] == "0"
    assert [float(v) for v in values[1:]] == pytest.approx([0.5, 0.5, 0.2, 0.4])


def test_export_cvat_writes_ultralytics_layout(tmp_path):
    for name in ("a.jpg", "b.jpg"):
        (tmp_path / name).write_bytes(b"jpg")
    out_path = tmp_path / "out.zip"

    export_cvat(
        {tmp_path / "a.jpg": ["0 0.5 0.5 0.2 0.4"], tmp_path / "b.jpg": []}, out_path
    )

    with zipfile.ZipFile(out_path) as archive:
        assert sorted(archive.namelist()) == [
            "data.yaml",
            "images/train/a.jpg",
            "images/train/b.jpg",
            "labels/train/a.txt",
            "labels/train/b.txt",
            "train.txt",
        ]
        assert archive.read("labels/train/a.txt") == b"0 0.5 0.5 0.2 0.4\n"
        assert archive.read("labels/train/b.txt") == b""
