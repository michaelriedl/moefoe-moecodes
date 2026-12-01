"""Samples of the code reader: one card polygon with its box and its code."""

import csv
import logging
from pathlib import Path
from typing import NamedTuple

import numpy as np

log = logging.getLogger(__name__)


class Sample(NamedTuple):
    """One labeled card polygon."""

    image_path: Path
    box: np.ndarray
    corners: np.ndarray
    readable: bool
    code: str
    video_id: str
    sighting: int


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def _strip(code: str) -> str:
    return code.replace("-", "")


def load_codes(dataset_dir: Path) -> list[dict[str, str]]:
    """Load the rows of the `codes.csv` files of all videos.

    Args:
        dataset_dir: Folder with one `<video_id>` folder for each video.
    """
    return [
        row
        for path in sorted(dataset_dir.glob("*/codes.csv"))
        for row in _read_csv(path)
    ]


def load_samples(dataset_dir: Path) -> list[Sample]:
    """Load one sample for each polygon of all videos.

    The box of a polygon is the box of its frame that contains the polygon
    center. A polygon without such a box is skipped.

    Args:
        dataset_dir: Folder with one `<video_id>` folder for each video.
    """
    samples = []
    for polygons_path in sorted(dataset_dir.glob("*/polygons.csv")):
        video_dir = polygons_path.parent
        video_id = video_dir.name
        detections = _read_csv(video_dir / "detections.csv")
        codes = {
            int(row["sighting"]): row
            for row in _read_csv(video_dir / "codes.csv")
            if row["kind"] == "code"
        }
        for row in _read_csv(polygons_path):
            frame = int(row["frame"])
            corners = np.array(
                [[float(row[f"x{i}"]), float(row[f"y{i}"])] for i in range(1, 5)]
            )
            cx, cy = corners.mean(axis=0)
            match = next(
                (
                    d
                    for d in detections
                    if int(d["frame"]) == frame
                    and float(d["x1"]) <= cx <= float(d["x2"])
                    and float(d["y1"]) <= cy <= float(d["y2"])
                ),
                None,
            )
            if match is None:
                log.warning(
                    "No box contains the polygon of frame %d in %s", frame, video_id
                )
                continue
            sighting = int(match["sighting"])
            samples.append(
                Sample(
                    image_path=video_dir / "images" / f"{video_id}_{frame:06d}.jpg",
                    box=np.array([float(match[k]) for k in ("x1", "y1", "x2", "y2")]),
                    corners=corners,
                    readable=row["readable"] == "1",
                    code=_strip(codes[sighting]["code"]) if sighting in codes else "",
                    video_id=video_id,
                    sighting=sighting,
                )
            )
    return samples


def val_sightings(
    codes: list[dict[str, str]], val_fraction: float
) -> tuple[set[tuple[str, int]], set[tuple[str, int]]]:
    """Choose the validation sightings.

    The validation sightings are the last sightings of each video. A validation
    sighting whose code also occurs in a training sighting is dropped.

    Args:
        codes: Rows of the `codes.csv` files of all videos.
        val_fraction: Share of the sightings of each video for validation.

    Returns:
        The validation sightings and the dropped sightings, as
        `(video_id, sighting)` pairs.
    """
    by_video: dict[str, list[int]] = {}
    for row in codes:
        by_video.setdefault(row["video_id"], []).append(int(row["sighting"]))
    val = set()
    for video_id, numbers in by_video.items():
        numbers = sorted(set(numbers))
        n_train = len(numbers) - round(len(numbers) * val_fraction)
        val |= {(video_id, n) for n in numbers[n_train:]}

    def code_of(row: dict[str, str]) -> str:
        return _strip(row["code"]) if row["kind"] == "code" else ""

    train_codes = {
        code_of(row)
        for row in codes
        if (row["video_id"], int(row["sighting"])) not in val
    } - {""}
    dropped = {
        (row["video_id"], int(row["sighting"]))
        for row in codes
        if (row["video_id"], int(row["sighting"])) in val
        and code_of(row) in train_codes
    }
    return val - dropped, dropped


def split_sightings(
    samples: list[Sample],
    val: set[tuple[str, int]],
    dropped: set[tuple[str, int]],
) -> tuple[list[Sample], list[Sample]]:
    """Split the samples into a training set and a validation set.

    A sample of a dropped sighting goes to neither set.

    Returns:
        The training samples and the validation samples.
    """
    train, val_samples = [], []
    for sample in samples:
        key = (sample.video_id, sample.sighting)
        if key in dropped:
            continue
        (val_samples if key in val else train).append(sample)
    return train, val_samples
