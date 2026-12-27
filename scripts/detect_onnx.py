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

import numpy as np
import onnxruntime as ort
from moecodes_device.detector import postprocess, preprocess
from moecodes_device.pipeline import run

DEVICE_CONFIG = Path("device/config.json")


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
    proposed = out_dir / video.stem / "proposed_codes.csv"
    if proposed.exists():
        raise FileExistsError(
            f"{proposed} can have checked codes. Use another out_dir."
        )
    config = json.loads(DEVICE_CONFIG.read_text())
    anchors = np.load(export_dir / "anchors.npy")
    info = json.loads((export_dir / "model.json").read_text())
    session = ort.InferenceSession(
        str(export_dir / "model.onnx"), providers=["CPUExecutionProvider"]
    )

    def detect(frame):
        cls_logits, bbox_regression = session.run(
            ["cls_logits", "bbox_regression"], {"image": preprocess(frame, info)}
        )
        return postprocess(
            np.asarray(cls_logits)[0],
            np.asarray(bbox_regression)[0],
            anchors,
            info,
            config["score_threshold"],
            frame.shape[:2],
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
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
