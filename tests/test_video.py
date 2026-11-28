import cv2
import numpy as np

from moecodes.video import extract_frames


def test_extract_frames_keeps_every_nth_frame(tmp_path):
    video_path = tmp_path / "vid.avi"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter.fourcc(*"MJPG"), 30, (64, 48)
    )
    for _ in range(10):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()

    extract_frames(video_path, tmp_path / "frames", stride=3)

    names = sorted(p.name for p in (tmp_path / "frames" / "vid" / "images").iterdir())
    assert names == [f"vid_{i:06d}.jpg" for i in (0, 3, 6, 9)]
