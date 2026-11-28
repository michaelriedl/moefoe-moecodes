import torch
from PIL import Image

from moecodes.detection import YoloDataset, build_model


def test_dataset_returns_pixel_boxes(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    Image.new("RGB", (200, 100)).save(tmp_path / "images" / "a.png")
    (tmp_path / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.4\n")

    image, target = YoloDataset([tmp_path / "images" / "a.png"])[0]

    assert image.shape == (3, 100, 200)
    assert target["boxes"].tolist() == [[80.0, 30.0, 120.0, 70.0]]
    assert target["labels"].tolist() == [1]


def test_frame_without_code_card_adds_classification_loss():
    model = build_model().train()
    target = {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}

    losses = model([torch.rand(3, 64, 64)] * 2, [target] * 2)

    assert losses["classification"] > 0
