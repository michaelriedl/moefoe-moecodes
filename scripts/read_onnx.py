"""Run the read stage of the device pipeline on the workstation.

The script uses onnxruntime instead of TensorRT. It writes the same output
as the Nano: the `code` columns of `detections.csv` and `codes.csv`.

Usage:
    uv run --extra cpu python scripts/read_onnx.py <video_out_dir> <export_dir>
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from moecodes_device.read import make_read_box, read_video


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
        export_dir: Folder with `corners.onnx`, `corners.json`, `reader.onnx`
            and `reader.json`.
    """
    read_box = make_read_box(
        onnx_engine(export_dir / "corners.onnx"),
        json.loads((export_dir / "corners.json").read_text()),
        onnx_engine(export_dir / "reader.onnx"),
        json.loads((export_dir / "reader.json").read_text()),
    )
    logging.info("Wrote %s", read_video(video_dir, read_box))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
