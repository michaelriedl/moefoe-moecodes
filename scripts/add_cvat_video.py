"""Add the labeled frames of one CVAT task to the Kaggle dataset folder.

Export the CVAT task in the "Ultralytics YOLO Detection 1.0" format without
images. The task must have all extracted frames of the video. The script
replaces `<out_dir>/<video_id>` with a copy of each frame from
`<frames_dir>/images` and its label file. A frame without boxes gets an empty
label file.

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
    """Write the frames and labels of one CVAT task in the Kaggle layout.

    Raises:
        ValueError: If the output folder is the frames folder, if the export
            does not have all extracted frames, or if a label file in the export
            has no frame.
    """
    video_dir = out_dir / frames_dir.name
    if video_dir.resolve() == frames_dir.resolve():
        raise ValueError(f"The output folder {video_dir} is the frames folder.")

    with zipfile.ZipFile(export_path) as archive:
        stems = {
            PurePosixPath(f).stem for f in archive.read("train.txt").decode().split()
        }
        expected = {p.stem for p in (frames_dir / "images").glob("*.jpg")}
        if stems != expected:
            raise ValueError(
                f"Frames missing in the export: {sorted(expected - stems)}. "
                f"Frames not in {frames_dir}: {sorted(stems - expected)}."
            )
        # The CVAT Ultralytics YOLO export puts the labels in `labels/train`.
        label_names = [n for n in archive.namelist() if n.startswith("labels/")]
        unknown = [
            n
            for n in label_names
            if n != f"labels/train/{PurePosixPath(n).stem}.txt"
            or PurePosixPath(n).stem not in stems
        ]
        if unknown:
            raise ValueError(f"Label files that match no frame: {unknown}.")
        labels = {PurePosixPath(n).stem: archive.read(n).decode() for n in label_names}

    shutil.rmtree(video_dir, ignore_errors=True)
    (video_dir / "images").mkdir(parents=True)
    (video_dir / "labels").mkdir()
    for stem in sorted(stems):
        (video_dir / "labels" / f"{stem}.txt").write_text(labels.get(stem, ""))
        shutil.copyfile(
            frames_dir / "images" / f"{stem}.jpg", video_dir / "images" / f"{stem}.jpg"
        )
    print(f"Wrote {len(stems)} frames of {frames_dir.name} to {out_dir}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
