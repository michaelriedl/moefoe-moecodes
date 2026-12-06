"""Run the read stage of the device pipeline on the workstation.

The script uses onnxruntime instead of TensorRT. It writes the same output
as the Nano: the `code` columns of `detections.csv` and `codes.csv`.
Run it from the repository root, because it reads `device/config.json`.

Usage:
    uv run --extra cpu python scripts/read_onnx.py <video_out_dir> <export_dir>
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from moecodes_device.read import load_keys, make_read_box, read_video

DEVICE_CONFIG = Path("device/config.json")


def onnx_engine(path: Path):
    """Make an engine of an ONNX file with the convention of `moecodes_device.read`."""
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    def engine(x: np.ndarray) -> list[np.ndarray]:
        return [np.asarray(y)[0] for y in session.run(None, {input_name: x})]

    return engine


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
    logging.info("Wrote %s", read_video(video_dir, read_box))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
