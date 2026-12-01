import json
import subprocess
from pathlib import Path

import pytest

from moecodes_device.download import download


def fake_ytdlp(tmp_path, script):
    path = tmp_path / "yt-dlp"
    path.write_text("#!/bin/sh\n" + script)
    path.chmod(0o755)
    return path


def test_download_returns_printed_path_and_selects_h264(tmp_path):
    fake = fake_ytdlp(
        tmp_path,
        f'echo "$@" > {tmp_path}/args.txt\necho noise\necho {tmp_path}/abc.mp4\n',
    )
    path = download("https://youtu.be/abc", tmp_path, 720, str(fake))
    assert path == tmp_path / "abc.mp4"
    args = (tmp_path / "args.txt").read_text()
    assert "bv*[height<=720][vcodec^=avc1]" in args
    assert "--no-playlist" in args


def test_configured_ytdlp_runs_from_the_run_folder(tmp_path, monkeypatch):
    config = json.loads((Path(__file__).parents[1] / "config.json").read_text())
    monkeypatch.chdir(tmp_path)
    fake_ytdlp(tmp_path, f"echo {tmp_path}/abc.mp4\n").rename(
        tmp_path / config["ytdlp"]
    )
    assert (
        download("https://youtu.be/abc", tmp_path, 720, config["ytdlp"]).name
        == "abc.mp4"
    )


def test_download_fails_when_ytdlp_fails(tmp_path):
    fake = fake_ytdlp(tmp_path, "exit 1\n")
    with pytest.raises(subprocess.CalledProcessError):
        download("https://youtu.be/abc", tmp_path, 720, str(fake))
