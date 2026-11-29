import importlib.util
import zipfile
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "add_cvat_video", Path(__file__).parents[1] / "scripts" / "add_cvat_video.py"
)
assert spec and spec.loader
add_cvat_video = importlib.util.module_from_spec(spec)
spec.loader.exec_module(add_cvat_video)


def make_export(path: Path, frames: list[str], labels: dict[str, str]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "train.txt", "".join(f"images/train/{f}.jpg\n" for f in frames)
        )
        for stem, text in labels.items():
            archive.writestr(f"labels/train/{stem}.txt", text)


@pytest.fixture
def frames_dir(tmp_path):
    frames_dir = tmp_path / "frames" / "vid"
    (frames_dir / "images").mkdir(parents=True)
    for stem in ("vid_0", "vid_5"):
        (frames_dir / "images" / f"{stem}.jpg").write_bytes(b"jpg")
    return frames_dir


def test_writes_all_frames_with_labels(tmp_path, frames_dir):
    export = tmp_path / "export.zip"
    make_export(export, ["vid_0", "vid_5"], {"vid_5": "0 0.5 0.5 0.2 0.4\n"})

    add_cvat_video.main(export, frames_dir, tmp_path / "out")

    labels = tmp_path / "out" / "vid" / "labels"
    assert (labels / "vid_0.txt").read_text() == ""
    assert (labels / "vid_5.txt").read_text() == "0 0.5 0.5 0.2 0.4\n"
    assert (tmp_path / "out" / "vid" / "images" / "vid_5.jpg").exists()


def test_rejects_export_with_missing_frames(tmp_path, frames_dir):
    export = tmp_path / "export.zip"
    make_export(export, ["vid_0"], {})

    with pytest.raises(ValueError, match="vid_5"):
        add_cvat_video.main(export, frames_dir, tmp_path / "out")
