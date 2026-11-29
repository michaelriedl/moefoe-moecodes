import pytest
import torch
from PIL import Image

from moecodes.detection import YoloDataset, build_model, sample_weights, split_frames


def test_dataset_returns_pixel_boxes(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    Image.new("RGB", (200, 100)).save(tmp_path / "images" / "a.png")
    (tmp_path / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.4\n")

    image, target = YoloDataset([tmp_path / "images" / "a.png"])[0]

    assert image.shape == (3, 100, 200)
    assert target["boxes"].tolist() == [[80.0, 30.0, 120.0, 70.0]]
    assert target["labels"].tolist() == [1]


def test_split_frames_takes_validation_from_end_of_each_video(tmp_path):
    for video in ("a", "b"):
        (tmp_path / video / "images").mkdir(parents=True)
        for i in range(5):
            (tmp_path / video / "images" / f"{video}_{i}.jpg").touch()

    train, val = split_frames(tmp_path, val_fraction=0.4)

    assert [p.stem for p in train] == ["a_0", "a_1", "a_2", "b_0", "b_1", "b_2"]
    assert [p.stem for p in val] == ["a_3", "a_4", "b_3", "b_4"]


def test_frame_without_code_card_adds_classification_loss():
    model = build_model(min_negatives=30).train()
    target = {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}

    losses = model([torch.rand(3, 64, 64)] * 2, [target] * 2)

    assert losses["classification"] > 0


def test_split_frames_keeps_short_video_in_training(tmp_path):
    (tmp_path / "a" / "images").mkdir(parents=True)
    (tmp_path / "a" / "images" / "a_00.jpg").touch()

    train, val = split_frames(tmp_path, val_fraction=0.2)

    assert [p.stem for p in train] == ["a_00"]
    assert val == []


def test_sample_weights_give_positive_fraction(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    paths = []
    for i, text in enumerate(["0 0.5 0.5 0.2 0.4\n", "", "", ""]):
        paths.append(tmp_path / "images" / f"{i}.jpg")
        (tmp_path / "labels" / f"{i}.txt").write_text(text)

    weights = sample_weights(paths, positive_fraction=0.25)

    assert weights == pytest.approx([0.25, 0.25, 0.25, 0.25])


def test_rotation_moves_boxes_with_frame(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    Image.new("RGB", (200, 100)).save(tmp_path / "images" / "a.png")
    (tmp_path / "labels" / "a.txt").write_text("0 0.25 0.25 0.1 0.2\n")

    _, target = YoloDataset([tmp_path / "images" / "a.png"], rotate_probability=1)[0]

    assert target["boxes"].tolist() == [[140.0, 65.0, 160.0, 85.0]]
