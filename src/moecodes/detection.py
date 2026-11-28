"""Dataset and model for the code card detector."""

from functools import partial
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import Dataset
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.models.detection import _utils as det_utils
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
from torchvision.ops import box_convert
from torchvision.transforms.functional import pil_to_tensor

NUM_CLASSES = 2  # Background and code card.


class YoloDataset(Dataset):
    """Frames and boxes from a folder in the YOLO format.

    The labels of frame `images/<name>.jpg` are in `labels/<name>.txt`. A frame
    without a label file has no boxes.
    """

    def __init__(self, image_paths: list[Path]) -> None:
        """Initialize the dataset.

        Args:
            image_paths: Paths of the frames in an `images` folder.
        """
        self.image_paths = image_paths

    def __len__(self) -> int:
        """Return the number of frames."""
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Tensor]]:
        """Return a frame and its target.

        Returns:
            The frame as a float tensor in [0, 1], and a target with `boxes` in
            pixel `xyxy` format and `labels`, where label 0 is the background.
        """
        path = self.image_paths[index]
        image = pil_to_tensor(Image.open(path).convert("RGB")).float() / 255
        _, height, width = image.shape

        label_path = path.parent.parent / "labels" / f"{path.stem}.txt"
        text = label_path.read_text() if label_path.exists() else ""
        rows = [[float(v) for v in line.split()] for line in text.splitlines()]
        values = torch.tensor(rows, dtype=torch.float32).reshape(-1, 5)

        scale = torch.tensor([width, height, width, height])
        boxes = box_convert(values[:, 1:] * scale, "cxcywh", "xyxy")
        labels = values[:, 0].long() + 1
        return image, {"boxes": boxes, "labels": labels}


def split_frames(
    data_dir: Path, negative_stride: int, val_fraction: float
) -> tuple[list[Path], list[Path]]:
    """Select the frames and split them into a training set and a validation set.

    The function keeps all frames with a code card and every n-th frame without
    one. The frames next to each other in a video are almost the same, so the
    split keeps the order of the frames: the validation set is the end of each
    video and does not overlap the training set.

    Args:
        data_dir: Folder with one `<video_id>/images` and `<video_id>/labels`
            folder for each video.
        negative_stride: Number of video frames between two kept frames without
            a code card.
        val_fraction: Share of the kept frames of each video for validation.

    Returns:
        The training frames and the validation frames.
    """
    train, val = [], []
    for image_dir in sorted(data_dir.glob("*/images")):
        paths = [
            path
            for index, path in enumerate(sorted(image_dir.glob("*.jpg")))
            if index % negative_stride == 0
            or (image_dir.parent / "labels" / f"{path.stem}.txt").read_text().strip()
        ]
        n_val = round(len(paths) * val_fraction)
        train += paths[:-n_val]
        val += paths[-n_val:]
    return train, val


def build_model() -> nn.Module:
    """Build an SSDLite detector with COCO weights and a new class head."""
    model = ssdlite320_mobilenet_v3_large(
        weights=SSDLite320_MobileNet_V3_Large_Weights.COCO_V1, detections_per_img=100
    )
    model.head.classification_head = SSDLiteClassificationHead(
        in_channels=det_utils.retrieve_out_channels(model.backbone, (320, 320)),
        num_anchors=model.anchor_generator.num_anchors_per_location(),
        num_classes=NUM_CLASSES,
        norm_layer=partial(nn.BatchNorm2d, eps=0.001, momentum=0.03),
    )
    return model
