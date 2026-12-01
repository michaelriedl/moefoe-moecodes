from pathlib import Path

import numpy as np

from moecodes.code_dataset import (
    Sample,
    load_codes,
    load_samples,
    split_sightings,
    val_sightings,
)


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
