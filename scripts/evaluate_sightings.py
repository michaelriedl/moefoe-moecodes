"""Compare the sightings of the device with the labels of the dataset.

Only the validation frames of each video count (the last `val_fraction` of the
frames), because the model trained on the other frames. Use the `val_fraction`
of the training run.

Usage:
    uv run python scripts/evaluate_sightings.py <detections.csv> \
        data/kaggle-dataset/frames data/videos <val_fraction>
"""

import csv
import math
import sys
from pathlib import Path

import cv2

from moecodes.dataset import read_label, split_frames


def evaluate(
    rows: list[dict[str, str]],
    val_times: list[float],
    positive_times: list[float],
    tolerance: float,
) -> dict[str, float]:
    """Compare the sightings with the labeled frames of one video.

    Args:
        rows: Rows of `detections.csv` with `sighting` and `time_s`.
        val_times: Times in seconds of the validation frames.
        positive_times: Times in seconds of the validation frames with a code card.
        tolerance: Time in seconds that extends each sighting on each side.

    Returns:
        The share of the labeled frames in a sighting, and the number of
        sightings in the validation part without a labeled frame.
    """
    times: dict[str, list[float]] = {}
    for row in rows:
        times.setdefault(row["sighting"], []).append(float(row["time_s"]))
    spans = [(min(t), max(t)) for t in times.values()]

    def in_span(time: float, span: tuple[float, float]) -> bool:
        return span[0] - tolerance <= time <= span[1] + tolerance

    found = sum(any(in_span(t, span) for span in spans) for t in positive_times)
    false_sightings = sum(
        span[0] >= min(val_times) and not any(in_span(t, span) for t in positive_times)
        for span in spans
    )
    return {
        "found_share": found / len(positive_times) if positive_times else math.nan,
        "false_sightings": false_sightings,
    }


def main(
    csv_path: Path, dataset_dir: Path, videos_dir: Path, val_fraction: float
) -> None:
    """Print the evaluation of each video in a `detections.csv` file.

    Args:
        csv_path: Path of the `detections.csv` file of the device.
        dataset_dir: Folder with one `<video_id>/images` and `<video_id>/labels`
            folder for each video.
        videos_dir: Folder with the source videos of the dataset frames.
        val_fraction: Share of the frames of each video for validation.

    Raises:
        FileNotFoundError: If a video with validation frames has no source video.
    """
    with csv_path.open() as file:
        rows = list(csv.DictReader(file))
    _, val_paths = split_frames(dataset_dir, val_fraction)

    for video_id in sorted({row["video_id"] for row in rows}):
        paths = [p for p in val_paths if p.parent.parent.name == video_id]
        if not paths:
            print(f"{video_id}: no labeled validation frames, skipped")
            continue
        video_paths = list(videos_dir.glob(f"{video_id}.*"))
        if not video_paths:
            raise FileNotFoundError(f"No source video for {video_id} in {videos_dir}")
        capture = cv2.VideoCapture(str(video_paths[0]))
        fps = capture.get(cv2.CAP_PROP_FPS)
        capture.release()

        # The frame name is `<video_id>_<frame>.jpg`.
        val_times = [int(p.stem.rsplit("_", 1)[1]) / fps for p in paths]
        positive_times = [
            t for t, p in zip(val_times, paths, strict=True) if read_label(p).strip()
        ]
        result = evaluate(
            [row for row in rows if row["video_id"] == video_id],
            val_times,
            positive_times,
            # One frame of the source video.
            tolerance=1 / fps,
        )
        print(
            f"{video_id}: {len(positive_times)} labeled frames, "
            f"found share {result['found_share']:.3f}, "
            f"false sightings {result['false_sightings']}"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]))
