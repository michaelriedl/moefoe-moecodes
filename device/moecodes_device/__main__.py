"""Command line: find and read the code cards in a YouTube video or a video file.

Usage:
    python3 -m moecodes_device <url_or_path> --out-dir <dir> [--config config.json]
"""

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

from moecodes_device.download import download


def main() -> None:
    """Download the video if necessary, then run the detector and the read stage.

    Each stage runs in a child process. Thus the CUDA context and the engine
    memory of the detector stage are free before the read stage starts.
    """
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
            args.video,
            video_dir,
            config["max_height"],
            config["ytdlp"],
            config["deno"],
            config["ytdlp_options"],
        )

    stages = [
        ["moecodes_device.detect", str(video_path), "--out-dir", str(args.out_dir)],
        ["moecodes_device.read", str(args.out_dir / video_path.stem)],
    ]
    for stage in stages:
        command = [sys.executable, "-m"] + stage + ["--config", str(args.config)]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
