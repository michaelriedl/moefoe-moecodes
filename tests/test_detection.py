from PIL import Image

from moecodes.detection import YoloDataset


def test_dataset_returns_pixel_boxes(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    Image.new("RGB", (200, 100)).save(tmp_path / "images" / "a.png")
    (tmp_path / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.4\n")

    image, target = YoloDataset([tmp_path / "images" / "a.png"])[0]

    assert image.shape == (3, 100, 200)
    assert target["boxes"].tolist() == [[80.0, 30.0, 120.0, 70.0]]
    assert target["labels"].tolist() == [1]
