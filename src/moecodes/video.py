"""Download videos from YouTube and extract their frames."""

import shutil
from pathlib import Path

import cv2
from moecodes_device.pipeline import frame_name
from pydantic import HttpUrl
from yt_dlp import YoutubeDL


def download_videos(urls: list[HttpUrl], out_dir: Path, max_height: int) -> list[Path]:
    """Download the videos without audio. Skip the videos that exist.

    Args:
        urls: YouTube URLs of the videos.
        out_dir: Folder for the `<video_id>.<ext>` files.
        max_height: Maximum video height in pixels.

    Returns:
        The paths of the video files, in the order of the URLs.
    """
    options = {
        "format": f"bv*[height<={max_height}]",
        "outtmpl": str(out_dir / "%(id)s.%(ext)s"),
        "quiet": True,
        "noprogress": True,
    }
    with YoutubeDL(options) as ydl:
        return [Path(ydl.prepare_filename(ydl.extract_info(str(url)))) for url in urls]


def extract_frames(video_path: Path, out_dir: Path, stride: int) -> None:
    """Save every n-th frame of a video as a JPEG file.

    The function replaces the frames of an earlier extraction.

    Args:
        video_path: Path of the video file.
        out_dir: Folder for the `<video_id>/images/<video_id>_<frame>.jpg` files.
        stride: Number of video frames between two saved frames.
    """
    video_id = video_path.stem
    image_dir = out_dir / video_id / "images"
    shutil.rmtree(image_dir, ignore_errors=True)
    image_dir.mkdir(parents=True)

    capture = cv2.VideoCapture(str(video_path))
    index = 0
    while capture.grab():
        if index % stride == 0:
            _, frame = capture.retrieve()
            cv2.imwrite(str(image_dir / frame_name(video_id, index)), frame)
        index += 1
    capture.release()
