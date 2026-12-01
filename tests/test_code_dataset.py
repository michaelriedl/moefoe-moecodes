from pathlib import Path

import cv2
import numpy as np

from moecodes.code_dataset import (
    CornerDataset,
    Sample,
    load_codes,
    load_samples,
    split_sightings,
    val_sightings,
)
from moecodes.reader_models import IMAGE_MEAN, IMAGE_STD


def make_sample(video_id: str, sighting: int, code: str) -> Sample:
    return Sample(
        Path("x.jpg"), np.zeros(4), np.zeros((4, 2)), True, code, video_id, sighting
    )


def test_split_uses_the_last_sightings_and_drops_seen_codes():
    codes = [
        {"video_id": "v", "sighting": str(s), "kind": "code", "code": code}
        for s, code in enumerate(["AAA-AAAA-AAA-AAA", "B" * 13, "C" * 13, "A" * 13])
    ]
    samples = [make_sample("v", s, "A" * 13) for s in range(4)]

    val, dropped = val_sightings(codes, 0.5)
    train, val_samples = split_sightings(samples, val, dropped)

    assert val == {("v", 2)}
    assert dropped == {("v", 3)}
    assert [s.sighting for s in train] == [0, 1]
    assert [s.sighting for s in val_samples] == [2]


def test_load_samples_matches_each_polygon_to_the_box_around_it(tmp_path):
    video = tmp_path / "v"
    (video / "images").mkdir(parents=True)
    (video / "images" / "v_000007.jpg").touch()
    (video / "detections.csv").write_text(
        "video_id,sighting,frame,time_s,x1,y1,x2,y2,score\n"
        "v,0,7,1.0,0,0,10,10,0.9\n"
        "v,1,7,1.0,50,50,100,100,0.9\n"
    )
    (video / "codes.csv").write_text(
        "video_id,sighting,kind,code,proposal,proposal_score\n"
        "v,0,unreadable,,,\n"
        "v,1,code,J7N-HGWV-DG9-TXJ,,\n"
    )
    (video / "polygons.csv").write_text(
        "frame,x1,y1,x2,y2,x3,y3,x4,y4,readable\n"
        "7,60,60,90,60,90,90,60,90,1\n"
        "7,500,500,510,500,510,510,500,510,1\n"
    )

    samples = load_samples(tmp_path)

    assert len(samples) == 1
    assert np.array_equal(samples[0].box, [50, 50, 100, 100])
    assert samples[0].corners.shape == (4, 2)
    assert samples[0].image_path == video / "images" / "v_000007.jpg"
    assert (samples[0].code, samples[0].sighting, samples[0].readable) == (
        "J7NHGWVDG9TXJ",
        1,
        True,
    )
    assert load_codes(tmp_path)[1]["code"] == "J7N-HGWV-DG9-TXJ"


def test_corner_augmentation_moves_the_corners_with_the_image(tmp_path):
    # A black frame with a white 5x5 square at each labeled corner; a box around them.
    corners = np.array([[88.0, 94.0], [112.0, 94.0], [112.0, 106.0], [88.0, 106.0]])
    frame = np.zeros((200, 200, 3), np.uint8)
    for x, y in corners.astype(int):
        frame[y - 2 : y + 3, x - 2 : x + 3] = 255
    cv2.imwrite(str(tmp_path / "f.png"), frame)
    sample = Sample(
        tmp_path / "f.png", np.array([80, 80, 120, 120]), corners, True, "", "v", 0
    )
    dataset = CornerDataset(
        [sample],
        64,
        0.1,
        augment=True,
        max_rotation_degrees=180,
        max_scale=0.1,
        max_shift=0.05,
    )
    mean, std = np.array(IMAGE_MEAN), np.array(IMAGE_STD)
    gray = ((0.5 - mean) / std).mean()  # The normalized value of a gray pixel.

    for _ in range(20):
        image, target = dataset[0]
        assert image.shape == (3, 64, 64)
        for x, y in (target.numpy().reshape(4, 2) * 64).round().astype(int):
            assert image[:, y - 1 : y + 2, x - 1 : x + 2].mean() > gray
