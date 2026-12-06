"""Find the code cards in a video file with the detector engine.

Usage:
    python3 -m moecodes_device.detect <video> --out-dir <dir> [--config config.json]
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from moecodes_device.detector import postprocess, preprocess
from moecodes_device.engine import TrtEngine
from moecodes_device.pipeline import run


def main() -> None:
    """Detect the code cards in one video file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path, help="Path of a video file")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = json.loads(args.config.read_text())

    # The binding names are the names of the ONNX export.
    engine = TrtEngine(
        Path(config["engine"]), "image", ["cls_logits", "bbox_regression"]
    )
    anchors = np.load(config["anchors"])
    info = json.loads(Path(config["model_info"]).read_text())

    def detect(frame):
        cls_logits, bbox_regression = engine(preprocess(frame, info))
        return postprocess(
            cls_logits,
            bbox_regression,
            anchors,
            info,
            config["score_threshold"],
            frame.shape[:2],
        )

    csv_path = run(
        args.video,
        args.out_dir,
        detect,
        config["capture_pipeline"],
        config["jpeg_quality"],
        config["max_gap_seconds"],
    )
    logging.info("Wrote %s", csv_path)


if __name__ == "__main__":
    main()
