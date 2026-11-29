import torch
from PIL import Image

from moecodes.detection import YoloDataset, build_model, split_frames


def test_dataset_returns_pixel_boxes(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    Image.new("RGB", (200, 100)).save(tmp_path / "images" / "a.png")
    (tmp_path / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.4\n")

    image, target = YoloDataset([tmp_path / "images" / "a.png"])[0]

    assert image.shape == (3, 100, 200)
    assert target["boxes"].tolist() == [[80.0, 30.0, 120.0, 70.0]]
    assert target["labels"].tolist() == [1]


def test_split_frames_samples_negatives_and_splits_each_video(tmp_path):
    for video in ("a", "b"):
        (tmp_path / video / "images").mkdir(parents=True)
        (tmp_path / video / "labels").mkdir()
        for i in range(10):
            (tmp_path / video / "images" / f"{video}_{i:02d}.jpg").touch()
            text = "0 0.5 0.5 0.2 0.4\n" if i in (3, 7) else ""
            (tmp_path / video / "labels" / f"{video}_{i:02d}.txt").write_text(text)

    train, val = split_frames(tmp_path, negative_stride=5, val_fraction=0.5)

    assert [p.stem for p in train] == ["a_00", "a_03", "b_00", "b_03"]
    assert [p.stem for p in val] == ["a_05", "a_07", "b_05", "b_07"]


def test_frame_without_code_card_adds_classification_loss():
    model = build_model(min_negatives=30).train()
    target = {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}

    losses = model([torch.rand(3, 64, 64)] * 2, [target] * 2)

    assert losses["classification"] > 0


def test_split_frames_keeps_short_video_in_training(tmp_path):
    (tmp_path / "a" / "images").mkdir(parents=True)
    (tmp_path / "a" / "labels").mkdir()
    (tmp_path / "a" / "images" / "a_00.jpg").touch()
    (tmp_path / "a" / "labels" / "a_00.txt").write_text("")

    train, val = split_frames(tmp_path, negative_stride=1, val_fraction=0.2)

    assert [p.stem for p in train] == ["a_00"]
    assert val == []
