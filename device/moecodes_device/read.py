"""Read the codes of the card boxes with the corner model and the recognizer.

Usage:
    python3 -m moecodes_device.read <video_dir> [--config config.json]
"""

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import cv2
import numpy as np

from moecodes_device.detector import preprocess
from moecodes_device.reader import (
    CODE_LENGTH,
    apply_crop,
    crop_matrix,
    crop_to_frame,
    ctc_decode,
    format_code,
    strip_input,
    vote,
    warp_strip,
)

log = logging.getLogger(__name__)

# Columns that the read stage adds to `detections.csv`.
READ_COLUMNS = ["code", "code_confidence"]
CODES_COLUMNS = ["video_id", "sighting", "code", "confidence", "reads"]

# An engine takes one input array with the batch dimension. It gives the output
# arrays without the batch dimension.
Engine = Callable[[np.ndarray], List[np.ndarray]]


def make_read_box(
    corner_engine: Engine, corner_info: dict, reader_engine: Engine, reader_info: dict
) -> Callable[[np.ndarray, np.ndarray], Tuple[str, np.ndarray]]:
    """Make a function that reads the code in one card box of a frame.

    Args:
        corner_engine: Engine of the corner model.
        corner_info: Values from `corners.json`.
        reader_engine: Engine of the recognizer.
        reader_info: Values from `reader.json`.

    Returns:
        A function of a BGR frame and a box `(x1, y1, x2, y2)` in frame pixels.
        It gives the text and the probability of each character.
    """
    size = corner_info["input_size"][0]
    strip_size = tuple(reader_info["strip_size"])

    def read_box(frame: np.ndarray, box: np.ndarray) -> Tuple[str, np.ndarray]:
        matrix = crop_matrix(box, corner_info["margin"], size)
        crop = apply_crop(frame, matrix, size)
        points = corner_engine(preprocess(crop, corner_info))[0].reshape(4, 2) * size
        corners = crop_to_frame(points, matrix)
        strip = warp_strip(frame, corners, strip_size)
        probs = reader_engine(strip_input(strip))[0]
        return ctc_decode(probs, reader_info["alphabet"])

    return read_box


def read_video(
    video_dir: Path,
    read_box: Callable[[np.ndarray, np.ndarray], Tuple[str, np.ndarray]],
) -> Path:
    """Read the code of each box of a video and vote one code for each sighting.

    The function adds the `code` and `code_confidence` columns to
    `detections.csv`. It replaces these columns if they exist.

    Args:
        video_dir: Output folder of the detector stage for one video.
        read_box: Function that gives the text and the character probabilities
            of a box `(x1, y1, x2, y2)` in a BGR frame.

    Returns:
        The path of `codes.csv`.

    Raises:
        OSError: If OpenCV cannot read a frame.
    """
    csv_path = video_dir / "detections.csv"
    with open(str(csv_path), newline="") as file:
        reader = csv.DictReader(file)
        columns = [c for c in reader.fieldnames or [] if c not in READ_COLUMNS]
        rows = list(reader)

    reads: Dict[Tuple[str, int], List[Tuple[str, np.ndarray]]] = {}
    for row in rows:
        name = f"{row['video_id']}_{int(row['frame']):06d}.jpg"
        frame = cv2.imread(str(video_dir / "frames" / name))
        if frame is None:
            raise OSError(f"OpenCV cannot read the frame {name}.")
        box = np.array([float(row[k]) for k in ("x1", "y1", "x2", "y2")])
        text, char_probs = read_box(frame, box)
        valid = len(text) == CODE_LENGTH
        row["code"] = format_code(text) if valid else text
        confidence = float(np.prod(char_probs)) if valid else 0.0
        row["code_confidence"] = f"{confidence:.4f}"
        key = (row["video_id"], int(row["sighting"]))
        reads.setdefault(key, []).append((text, char_probs))

    with open(str(csv_path), "w", newline="") as file:
        writer = csv.DictWriter(file, columns + READ_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    codes_path = video_dir / "codes.csv"
    with open(str(codes_path), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(CODES_COLUMNS)
        for (video_id, sighting), sighting_reads in sorted(reads.items()):
            code, confidence, n_valid = vote(sighting_reads)
            writer.writerow([video_id, sighting, code, f"{confidence:.4f}", n_valid])
    return codes_path


def main() -> None:
    """Read the codes of one video folder of the detector stage."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video_dir", type=Path, help="Output folder of one video")
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = json.loads(args.config.read_text())

    # Import TensorRT only here, so that `read_video` works without it.
    from moecodes_device.engine import TrtEngine

    # The binding names are the names of the ONNX export.
    corner_engine = TrtEngine(Path(config["corner_engine"]), "image", ["corners"])
    reader_engine = TrtEngine(Path(config["reader_engine"]), "strip", ["probs"])
    corner_info = json.loads(Path(config["corner_info"]).read_text())
    reader_info = json.loads(Path(config["reader_info"]).read_text())
    read_box = make_read_box(corner_engine, corner_info, reader_engine, reader_info)
    log.info("Wrote %s", read_video(args.video_dir, read_box))


if __name__ == "__main__":
    main()
