"""Run the read stage of the device pipeline on the workstation.

The script uses onnxruntime instead of TensorRT. It writes the same output
as the Nano: the `code` columns of `detections.csv` and `codes.csv`.
Run it from the repository root, because it reads `device/config.json`.

Usage:
    uv run python scripts/read_onnx.py <video_out_dir> <export_dir>
"""

import json
import logging
import sys
from pathlib import Path

import cv2
from moecodes_device.qr import make_read_qr
from moecodes_device.read import load_keys, make_read_box, read_video

from moecodes.onnx_engine import DEVICE_CONFIG, onnx_engine


def main(video_dir: Path, export_dir: Path) -> None:
    """Read the codes of one video folder of the detector stage.

    Args:
        video_dir: Output folder of the detector stage for one video.
        export_dir: Folder with `det.onnx`, `rec.onnx` and `rec_keys.txt`.
    """
    config = json.loads(DEVICE_CONFIG.read_text())
    read_box = make_read_box(
        onnx_engine(export_dir / "det.onnx"),
        config["det_size"],
        onnx_engine(export_dir / "rec.onnx"),
        config["rec_size"],
        load_keys(export_dir / "rec_keys.txt"),
    )
    read_qr = make_read_qr(config["qr_width"], config["qr_padding"])
    logging.info("Wrote %s", read_video(video_dir, read_box, read_qr))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
