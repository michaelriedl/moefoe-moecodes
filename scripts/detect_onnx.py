"""Run the detector stage of the device pipeline on the workstation.

The script uses onnxruntime instead of TensorRT. It writes the same output
as the Nano: the sighting frames and `detections.csv`.

Usage:
    uv run python scripts/detect_onnx.py <video> <out_dir> <export_dir>
"""

import json
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
from moecodes_device.detector import make_detect
from moecodes_device.pipeline import run

from moecodes.codes import CODES_FILE
from moecodes.onnx_engine import DEVICE_CONFIG, onnx_engine


def main(video: Path, out_dir: Path, export_dir: Path) -> None:
    """Find the code cards in a video file.

    Args:
        video: Path to the video file.
        out_dir: Folder for the output. The script adds a folder for the video.
        export_dir: Folder with `model.onnx`, `anchors.npy` and `model.json`.

    Raises:
        FileExistsError: If the video folder has `proposed_codes.csv`. The run
            deletes the video folder, and that file can have checked codes.
    """
    proposed = out_dir / video.stem / CODES_FILE
    if proposed.exists():
        raise FileExistsError(
            f"{proposed} can have checked codes. Use another out_dir."
        )
    config = json.loads(DEVICE_CONFIG.read_text())
    # The export gives the outputs in the order `cls_logits`, `bbox_regression`.
    detect = make_detect(
        onnx_engine(export_dir / "model.onnx"),
        np.load(export_dir / "anchors.npy"),
        json.loads((export_dir / "model.json").read_text()),
        config["score_threshold"],
    )

    csv_path = run(
        video,
        out_dir,
        detect,
        "",
        config["jpeg_quality"],
        config["max_gap_seconds"],
    )
    logging.info("Wrote %s", csv_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
