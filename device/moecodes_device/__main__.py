"""Command line: find the code cards in a YouTube video or a video file.

Usage:
    python3 -m moecodes_device <url_or_path> --out-dir <dir> [--config config.json]
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from moecodes_device.detector import postprocess, preprocess
from moecodes_device.download import download
from moecodes_device.pipeline import run


def main() -> None:
    """Download the video if necessary, then detect the code cards."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", help="YouTube URL or path of a video file")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    config = json.loads(args.config.read_text())
    video_path = Path(args.video)
    if not video_path.is_file():
        video_dir = Path(config["video_dir"])
        video_dir.mkdir(parents=True, exist_ok=True)
        video_path = download(
            args.video, video_dir, config["max_height"], config["ytdlp"]
        )

    # Import TensorRT only here, so that a download works without it.
    from moecodes_device.engine import TrtEngine

    engine = TrtEngine(Path(config["engine"]))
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
        video_path,
        args.out_dir,
        detect,
        config["capture_pipeline"],
        config["jpeg_quality"],
        config["max_gap_seconds"],
    )
    logging.info("Wrote %s", csv_path)


if __name__ == "__main__":
    main()
