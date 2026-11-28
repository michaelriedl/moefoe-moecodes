import pytest

from moecodes.kaggle import convert


def test_convert_writes_yolo_labels(tmp_path):
    src = tmp_path / "src"
    (src / "images").mkdir(parents=True)
    (src / "images" / "a.jpg").write_bytes(b"jpg")
    (src / "labels.csv").write_text(
        "UNASSIGNED,a.jpg,Code Card,0.2,0.1,0.6,0.1,0.6,0.5,0.2,0.5\n"
    )

    convert(src, tmp_path / "out")

    assert (tmp_path / "out" / "images" / "a.jpg").read_bytes() == b"jpg"
    values = (tmp_path / "out" / "labels" / "a.txt").read_text().split()
    assert values[0] == "0"
    assert [float(v) for v in values[1:]] == pytest.approx([0.4, 0.3, 0.4, 0.4])
