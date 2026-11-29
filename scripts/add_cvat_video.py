"""Add the labeled frames of one CVAT task to the Kaggle dataset folder.

Export the CVAT task in the "Ultralytics YOLO Detection 1.0" format without
images. The script copies each frame in the export from `<frames_dir>/images`
to `<out_dir>/<video_id>/images`, and writes its label file to
`<out_dir>/<video_id>/labels`. A frame without boxes gets an empty label file.

Usage:
    uv run python scripts/add_cvat_video.py <export.zip> data/frames/<video_id> \
        data/kaggle-dataset/frames
    uvx --with six kaggle datasets version -p data/kaggle-dataset -r zip -m <msg>

The Kaggle CLI uploads each subfolder of `data/kaggle-dataset` as a zip file, and
Kaggle extracts the zip contents to the dataset root. The extra `frames` folder
keeps the `<video_id>` folders in the dataset. Put `dataset-metadata.json` in
`data/kaggle-dataset`.
"""

import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath


def main(export_path: Path, frames_dir: Path, out_dir: Path) -> None:
    """Write the frames and labels of one CVAT task in the Kaggle layout."""
    image_dir = out_dir / frames_dir.name / "images"
    label_dir = out_dir / frames_dir.name / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(export_path) as archive:
        names = set(archive.namelist())
        frames = archive.read("train.txt").decode().split()
        for frame in frames:
            stem = PurePosixPath(frame).stem
            label = f"labels/train/{stem}.txt"
            text = archive.read(label).decode() if label in names else ""
            (label_dir / f"{stem}.txt").write_text(text)
            shutil.copyfile(
                frames_dir / "images" / f"{stem}.jpg", image_dir / f"{stem}.jpg"
            )
    print(f"Wrote {len(frames)} frames of {frames_dir.name} to {out_dir}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
