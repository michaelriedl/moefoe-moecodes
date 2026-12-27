"""Download of a YouTube video with the yt-dlp binary."""

import subprocess
from pathlib import Path


def download(url: str, out_dir: Path, max_height: int, ytdlp: str, deno: str) -> Path:
    """Download the H.264 video stream of a YouTube video without audio.

    The Jetson Nano decodes H.264 in hardware but not AV1, so the function
    selects the H.264 stream with the highest height up to `max_height`, and
    then the highest frame rate.

    Args:
        url: URL of the video.
        out_dir: Folder for the `<video_id>.<ext>` file.
        max_height: Maximum video height in pixels.
        ytdlp: Path of the yt-dlp binary.
        deno: Path of the Deno binary. yt-dlp needs a JavaScript runtime for YouTube.

    Returns:
        The path of the video file.

    Raises:
        subprocess.CalledProcessError: If yt-dlp fails, for example if the video
            has no H.264 stream.
    """
    result = subprocess.run(
        [
            ytdlp,
            "--js-runtimes",
            "deno:" + deno,
            "-f",
            f"bv*[height<={max_height}][vcodec^=avc1]",
            "-S",
            "res,fps",
            "--no-playlist",
            "--print",
            "after_move:filepath",
            "-o",
            str(out_dir / "%(id)s.%(ext)s"),
            url,
        ],
        stdout=subprocess.PIPE,
        universal_newlines=True,  # noqa: UP021 (Python 3.6 has no `text`.)
        check=True,
    )
    return Path(result.stdout.splitlines()[-1])
