"""Build the Kaggle dataset folder from a labeled video of the original pipeline.

The video folder has the frames in `images/<part>/<frame>.png` and one label
file for each frame in `labels/yolo/<part>/<frame>.txt`. The name of a part is
`<video_id>_<nn>`. The script writes all frames as JPEG files and copies all
labels to `<out_dir>/<video_id>/images` and `<out_dir>/<video_id>/labels`, with
the frame names `<part>_<frame>`.

Usage:
    uv run python scripts/build_kaggle_dataset.py <video_dir> data/kaggle-dataset/frames
    uvx --with six kaggle datasets version -p data/kaggle-dataset -r zip -m <msg>

The Kaggle CLI uploads each subfolder of `data/kaggle-dataset` as a zip file, and
Kaggle extracts the zip contents to the dataset root. The extra `frames` folder
keeps the `<video_id>` folders in the dataset. Put `dataset-metadata.json` in
`data/kaggle-dataset`.
"""

import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2


def convert(png_path: Path, jpg_path: Path) -> None:
    """Convert one PNG frame to a JPEG file with quality 95."""
    image = cv2.imread(str(png_path))
    if image is None:
        raise FileNotFoundError(f"Cannot read the frame {png_path}")
    cv2.imwrite(str(jpg_path), image, [cv2.IMWRITE_JPEG_QUALITY, 95])


def main(video_dir: Path, out_dir: Path) -> None:
    """Write the frames and labels of one video in the Kaggle layout."""
    label_paths = sorted((video_dir / "labels" / "yolo").glob("*/*.txt"))
    video_id = label_paths[0].parent.name.rsplit("_", 1)[0]
    image_dir = out_dir / video_id / "images"
    label_dir = out_dir / video_id / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for label_path in label_paths:
        part, frame = label_path.parent.name, label_path.stem
        shutil.copyfile(label_path, label_dir / f"{part}_{frame}.txt")
        png_path = video_dir / "images" / part / f"{frame}.png"
        jobs.append((png_path, image_dir / f"{part}_{frame}.jpg"))

    with ProcessPoolExecutor() as pool:
        list(pool.map(convert, *zip(*jobs, strict=True), chunksize=64))
    print(f"Wrote {len(jobs)} frames of {video_id} to {out_dir}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
