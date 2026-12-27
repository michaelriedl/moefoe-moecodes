"""Read the codes of the card boxes from their QR codes and text.

The QR code of a box gives its code. A box without a QR code goes to the
PP-OCRv5 text detector and recognizer.

Usage:
    python3 -m moecodes_device.read <video_dir> [--config config.json]
"""

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from moecodes_device.pipeline import frame_name
from moecodes_device.qr import make_read_qr
from moecodes_device.reader import (
    align_partial,
    card_crop,
    ctc_decode,
    det_input,
    format_code,
    normalize_code,
    rec_input,
    text_boxes,
    vote,
    warp_box,
)

log = logging.getLogger(__name__)

# Columns that the read stage adds to `detections.csv`.
READ_COLUMNS = ["code", "code_confidence"]
CODES_COLUMNS = ["video_id", "sighting", "code", "confidence", "reads"]

# An engine takes one input array with the batch dimension. It gives the output
# arrays without the batch dimension.
Engine = Callable[[np.ndarray], List[np.ndarray]]
# A read is a code from `normalize_code` or `align_partial` and its score.
Read = Tuple[str, float]


def make_read_box(
    det_engine: Engine,
    det_size: int,
    rec_engine: Engine,
    rec_size: Sequence[int],
    keys: Sequence[str],
) -> Callable[[np.ndarray, np.ndarray], List[Read]]:
    """Make a function that reads the codes in one card box of a frame.

    The function reads each text line two times: as it is and turned by 180
    degrees. Thus the code of an upside-down card is also read.

    Args:
        det_engine: Engine of the text detector.
        det_size: Side of the square detector input in pixels.
        rec_engine: Engine of the recognizer.
        rec_size: Recognizer input `(height, width)` in pixels.
        keys: Characters of the recognizer classes after the blank.

    Returns:
        A function of a BGR frame and a box `(x1, y1, x2, y2)` in frame pixels.
        It gives the code reads of the box.
    """

    def read_box(frame: np.ndarray, box: np.ndarray) -> List[Read]:
        crop = card_crop(frame, box)
        x, scale = det_input(crop, det_size)
        reads = []
        for points in text_boxes(det_engine(x)[0][0], scale):
            line = warp_box(crop, points)
            for image in (line, cv2.rotate(line, cv2.ROTATE_180)):
                probs = rec_engine(rec_input(image, rec_size[0], rec_size[1]))[0]
                text, char_probs = ctc_decode(probs, keys)
                code = normalize_code(text) or align_partial(text)
                if code:
                    reads.append((code, float(char_probs.mean())))
        return reads

    return read_box


def read_video(
    video_dir: Path,
    read_box: Callable[[np.ndarray, np.ndarray], List[Read]],
    read_qr: Callable[[np.ndarray, np.ndarray], Optional[str]],
) -> Path:
    """Read the code of each box of a video and vote one code for each sighting.

    A box with a QR code gets its code without a text read. The QR codes of a
    sighting vote for its code. A sighting without a QR code uses its text reads.

    The function adds the `code` and `code_confidence` columns to
    `detections.csv`. It replaces these columns if they exist.

    Args:
        video_dir: Output folder of the detector stage for one video.
        read_box: Function that gives the code reads of a box `(x1, y1, x2, y2)`
            in a BGR frame.
        read_qr: Function that gives the code in the QR code of a box, or None.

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

    reads: Dict[Tuple[str, int], List[Read]] = {}
    qr_reads: Dict[Tuple[str, int], List[Read]] = {}
    for row in rows:
        name = frame_name(row["video_id"], int(row["frame"]))
        frame = cv2.imread(str(video_dir / "frames" / name))
        if frame is None:
            raise OSError(f"OpenCV cannot read the frame {name}.")
        box = np.array([float(row[k]) for k in ("x1", "y1", "x2", "y2")])
        key = (row["video_id"], int(row["sighting"]))
        qr_code = read_qr(frame, box)
        if qr_code:
            qr_reads.setdefault(key, []).append((qr_code, 1.0))
            box_reads = [(qr_code, 1.0)]
        else:
            box_reads = read_box(frame, box)
            reads.setdefault(key, []).extend(box_reads)
        # The row gets the read with the best score.
        code, score = max(box_reads, key=lambda r: r[1], default=("", 0.0))
        row["code"] = format_code(code) if code else ""
        row["code_confidence"] = f"{score:.4f}"

    with open(str(csv_path), "w", newline="") as file:
        writer = csv.DictWriter(file, columns + READ_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    codes_path = video_dir / "codes.csv"
    with open(str(codes_path), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(CODES_COLUMNS)
        for key in sorted(set(reads) | set(qr_reads)):
            video_id, sighting = key
            code, confidence, n_reads = vote(qr_reads.get(key) or reads[key])
            writer.writerow([video_id, sighting, code, f"{confidence:.4f}", n_reads])
    return codes_path


def load_keys(path: Path) -> List[str]:
    """Load the recognizer characters, one on each line of a UTF-8 file."""
    with open(str(path), encoding="utf-8") as file:
        return [line.rstrip("\n") for line in file]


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

    # The binding names are the names of the paddle2onnx export.
    det_engine = TrtEngine(Path(config["det_engine"]), "x", ["fetch_name_0"])
    rec_engine = TrtEngine(Path(config["rec_engine"]), "x", ["fetch_name_0"])
    read_box = make_read_box(
        det_engine,
        config["det_size"],
        rec_engine,
        config["rec_size"],
        load_keys(Path(config["rec_keys"])),
    )
    read_qr = make_read_qr(config["qr_width"], config["qr_padding"])
    log.info("Wrote %s", read_video(args.video_dir, read_box, read_qr))


if __name__ == "__main__":
    main()
