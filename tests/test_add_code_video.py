import csv
import importlib.util
import zipfile
from pathlib import Path

import numpy as np
import pytest

from moecodes import cvat

spec = importlib.util.spec_from_file_location(
    "add_code_video", Path(__file__).parents[1] / "scripts" / "add_code_video.py"
)
assert spec and spec.loader
add_code_video = importlib.util.module_from_spec(spec)
spec.loader.exec_module(add_code_video)

CODES_HEADER = "video_id,sighting,kind,code,proposal,proposal_score\n"


def make_input(tmp_path: Path, codes_row: str) -> tuple[Path, Path]:
    src = tmp_path / "codes" / "vid"
    (src / "frames").mkdir(parents=True)
    (src / "frames" / "vid_000010.jpg").write_bytes(b"jpg")
    (src / "detections.csv").write_text(
        "video_id,sighting,frame,time_s,x1,y1,x2,y2,score\nvid,0,10,0.2,1,2,3,4,0.9\n"
    )
    (src / "proposed_codes.csv").write_text(CODES_HEADER + codes_row)
    polygons = {
        "vid_000010.jpg": [(np.array([[9.0, 1], [1, 1], [1, 5], [9, 5]]), True)]
    }
    export = tmp_path / "export.zip"
    with zipfile.ZipFile(export, "w") as archive:
        archive.writestr("annotations.xml", cvat.write_polygons(polygons, (720, 1280)))
    return export, src


def test_writes_the_dataset_layout(tmp_path):
    export, src = make_input(
        tmp_path, "vid,0,code,J7N-HGWV-DG9-TXJ,J7N-HGWV-DG9-TXJ,0.9\n"
    )

    add_code_video.main(export, src, tmp_path / "out")

    out = tmp_path / "out" / "vid"
    assert (out / "images" / "vid_000010.jpg").exists()
    assert (out / "detections.csv").read_text() == (src / "detections.csv").read_text()
    assert (out / "codes.csv").read_text() == (src / "proposed_codes.csv").read_text()
    with open(out / "polygons.csv") as f:
        rows = list(csv.DictReader(f))
    assert rows == [
        {
            "frame": "10",
            "x1": "9.0",
            "y1": "1.0",
            "x2": "1.0",
            "y2": "1.0",
            "x3": "1.0",
            "y3": "5.0",
            "x4": "9.0",
            "y4": "5.0",
            "readable": "1",
        }
    ]


def test_rejects_a_code_on_a_no_card_row(tmp_path):
    export, src = make_input(tmp_path, "vid,0,no_card,J7N-HGWV-DG9-TXJ,,\n")

    with pytest.raises(ValueError, match="no_card"):
        add_code_video.main(export, src, tmp_path / "out")
