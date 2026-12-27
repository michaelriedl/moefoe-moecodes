"""Detection of the code cards in all frames of one video."""

import csv
import logging
import shutil
import time
from pathlib import Path
from typing import Callable, Tuple

import cv2
import numpy as np

from moecodes_device.sightings import group_sightings

log = logging.getLogger(__name__)

CSV_COLUMNS = [
    "video_id",
    "sighting",
    "frame",
    "time_s",
    "x1",
    "y1",
    "x2",
    "y2",
    "score",
]

Detector = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]


def frame_name(video_id: str, frame: int) -> str:
    """Give the file name of a saved frame, for example `abc_000042.jpg`."""
    return f"{video_id}_{frame:06d}.jpg"


def open_capture(path: Path, pipeline: str) -> cv2.VideoCapture:
    """Open a video file for decoding.

    Args:
        path: Path of the video file.
        pipeline: GStreamer pipeline with a `{path}` field. If it is empty,
            OpenCV selects the decoder.

    Raises:
        OSError: If OpenCV cannot open the video.
    """
    if pipeline:
        capture = cv2.VideoCapture(pipeline.format(path=path), cv2.CAP_GSTREAMER)
    else:
        capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"OpenCV cannot open the video {path}.")
    return capture


def run(
    video_path: Path,
    out_dir: Path,
    detect: Detector,
    capture_pipeline: str,
    jpeg_quality: int,
    max_gap_seconds: float,
) -> Path:
    """Save the frames with a code card and write their boxes to a CSV file.

    The function replaces the output of an earlier run on the same video.

    Args:
        video_path: Path of the video file. Its name is the video ID.
        out_dir: Folder for the `<video_id>/frames` folder and the
            `<video_id>/detections.csv` file.
        detect: Function that returns the boxes in `xyxy` frame pixels and the
            scores of the code cards in a BGR frame.
        capture_pipeline: GStreamer pipeline with a `{path}` field. If it is
            empty, OpenCV selects the decoder.
        jpeg_quality: JPEG quality of the saved frames, from 0 to 100.
        max_gap_seconds: Maximum time between two frames of one sighting.

    Returns:
        The path of the CSV file.

    Raises:
        OSError: If OpenCV cannot open or read the video, or cannot save a frame.
        ValueError: If the video has no frame rate.
    """
    capture = open_capture(video_path, capture_pipeline)
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError(f"The video {video_path} has no frame rate.")
    # Read the first frame before the earlier output is deleted. A capture can
    # open and give no frames, for example if the decoder is missing.
    ok, frame = capture.read()
    if not ok:
        raise OSError(f"OpenCV cannot read a frame of the video {video_path}.")

    video_id = video_path.stem
    video_dir = out_dir / video_id
    shutil.rmtree(str(video_dir), ignore_errors=True)
    frames_dir = video_dir / "frames"
    frames_dir.mkdir(parents=True)

    detections = []  # (frame, box, score) for each box.
    frames = []  # Number of each frame with a code card.
    jpeg_options = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    start = time.monotonic()
    frame_index = 0
    while ok:
        boxes, scores = detect(frame)
        if len(boxes):
            frames.append(frame_index)
            name = frame_name(video_id, frame_index)
            if not cv2.imwrite(str(frames_dir / name), frame, jpeg_options):
                raise OSError(f"OpenCV cannot save the frame {frames_dir / name}.")
            for box, score in zip(boxes, scores):
                detections.append((frame_index, box, score))
        frame_index += 1
        ok, frame = capture.read()
    capture.release()
    elapsed = time.monotonic() - start

    times = [frame / fps for frame in frames]
    sightings = group_sightings(times, max_gap_seconds)
    sighting_of_frame = dict(zip(frames, sightings))
    csv_path = video_dir / "detections.csv"
    with open(str(csv_path), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_COLUMNS)
        for frame, box, score in detections:
            writer.writerow(
                [
                    video_id,
                    sighting_of_frame[frame],
                    frame,
                    f"{frame / fps:.4f}",
                ]
                + [f"{v:.1f}" for v in box]
                + [f"{score:.4f}"]
            )

    log.info(
        "%d frames in %.1f s (%.1f frames/s), %d sightings",
        frame_index,
        elapsed,
        frame_index / elapsed if elapsed else 0.0,
        len(set(sightings)),
    )
    return csv_path
