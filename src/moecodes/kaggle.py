"""Import the Kaggle bootstrap dataset in the YOLO format."""

import csv
import shutil
from collections import defaultdict
from pathlib import Path

import kagglehub

CLASS_ID = 0


def to_yolo(row: list[str]) -> str:
    """Convert one TFLite Model Maker CSV row to a YOLO label line.

    Args:
        row: CSV fields `set, file, label, x1, y1, x2, y2, x3, y3, x4, y4` with
            normalized corner coordinates.

    Returns:
        The line `class x_center y_center width height` with normalized values.
    """
    xs = [float(v) for v in row[3::2]]
    ys = [float(v) for v in row[4::2]]
    x_min, x_max, y_min, y_max = min(xs), max(xs), min(ys), max(ys)
    box = ((x_min + x_max) / 2, (y_min + y_max) / 2, x_max - x_min, y_max - y_min)
    return f"{CLASS_ID} " + " ".join(f"{v:.6f}" for v in box)


def convert(src_dir: Path, out_dir: Path) -> None:
    """Convert a TFLite Model Maker dataset to the YOLO format.

    Args:
        src_dir: Folder with `labels.csv` and an `images` folder.
        out_dir: Folder for the `images` and `labels` output folders.
    """
    labels: defaultdict[str, list[str]] = defaultdict(list)
    with open(src_dir / "labels.csv", newline="") as f:
        for row in csv.reader(f):
            labels[row[1]].append(to_yolo(row))

    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    for name, lines in labels.items():
        shutil.copy(src_dir / "images" / name, out_dir / "images" / name)
        label_path = (out_dir / "labels" / name).with_suffix(".txt")
        label_path.write_text("\n".join(lines) + "\n")


def import_kaggle(dataset: str, out_dir: Path) -> None:
    """Download the Kaggle dataset and convert it to the YOLO format.

    Args:
        dataset: Kaggle slug of the dataset.
        out_dir: Folder for the `images` and `labels` output folders.
    """
    download_dir = Path(kagglehub.dataset_download(dataset))
    convert(download_dir / "tflite_model_maker_data", out_dir)
