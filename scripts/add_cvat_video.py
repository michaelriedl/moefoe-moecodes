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
        ValueError: If the export does not have all extracted frames.
    """
    with zipfile.ZipFile(export_path) as archive:
        names = set(archive.namelist())
        stems = sorted(
            PurePosixPath(f).stem for f in archive.read("train.txt").decode().split()
        )
        expected = sorted(p.stem for p in (frames_dir / "images").glob("*.jpg"))
        if stems != expected:
            raise ValueError(
                f"The export has {len(stems)} frames, but {frames_dir} has "
                f"{len(expected)}. Put all frames of the video in the CVAT task."
            )

        video_dir = out_dir / frames_dir.name
        shutil.rmtree(video_dir, ignore_errors=True)
        image_dir = video_dir / "images"
        label_dir = video_dir / "labels"
        image_dir.mkdir(parents=True)
        label_dir.mkdir()
        for stem in stems:
            label = f"labels/train/{stem}.txt"
            text = archive.read(label).decode() if label in names else ""
            (label_dir / f"{stem}.txt").write_text(text)
            shutil.copyfile(
                frames_dir / "images" / f"{stem}.jpg", image_dir / f"{stem}.jpg"
            )
    print(f"Wrote {len(stems)} frames of {frames_dir.name} to {out_dir}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
