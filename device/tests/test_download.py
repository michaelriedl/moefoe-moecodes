import json
from pathlib import Path

from moecodes_device.download import download


def test_download_returns_printed_path_and_selects_h264(tmp_path, monkeypatch):
    # Run the yt-dlp of config.json from the run folder, as on the device.
    config = json.loads((Path(__file__).parents[1] / "config.json").read_text())
    ytdlp = config["ytdlp"]
    monkeypatch.chdir(tmp_path)
    fake = tmp_path / ytdlp
    fake.write_text(
        f'#!/bin/sh\necho "$@" > {tmp_path}/args.txt\n'
        f"echo noise\necho {tmp_path}/abc.mp4\n"
    )
    fake.chmod(0o755)

    path = download(
        "https://youtu.be/abc",
        tmp_path,
        720,
        ytdlp,
        config["deno"],
        ["--sleep-requests", "1.5"],
    )

    assert path == tmp_path / "abc.mp4"
    args = (tmp_path / "args.txt").read_text()
    assert "bv*[height<=720][vcodec^=avc1]" in args
    assert "--no-playlist" in args
    assert "--js-runtimes deno:./deno" in args
    assert "--sleep-requests 1.5" in args
