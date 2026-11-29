"""Dataset and model for the code card detector."""

from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import Dataset
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.models.detection import _utils as det_utils
from torchvision.models.detection.ssd import SSD
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
from torchvision.ops import box_convert
from torchvision.transforms.functional import pil_to_tensor

NUM_CLASSES = 2  # Background and code card.


class MinNegativesSSD(SSD):
    """SSD that also learns from frames without a code card.

    The SSD hard negative mining keeps 3 negative anchors for each positive
    anchor of a frame. A frame without a code card then adds no loss. This class
    keeps at least `min_negatives` negative anchors for each frame.
    """

    min_negatives: int

    def compute_loss(
        self,
        targets: list[dict[str, Tensor]],
        head_outputs: dict[str, Tensor],
        anchors: list[Tensor],
        matched_idxs: list[Tensor],
    ) -> dict[str, Tensor]:
        """Compute the SSD losses with a minimum number of negatives per frame."""
        losses = super().compute_loss(targets, head_outputs, anchors, matched_idxs)

        cls_targets = torch.stack(
            [
                torch.where(m >= 0, t["labels"][m.clamp(min=0)], 0)
                if t["labels"].numel()
                else torch.zeros_like(m)
                for t, m in zip(targets, matched_idxs, strict=True)
            ]
        )
        cls_logits = head_outputs["cls_logits"]
        cls_loss = F.cross_entropy(
            cls_logits.flatten(0, 1), cls_targets.flatten(), reduction="none"
        ).view(cls_targets.shape)

        foreground = cls_targets > 0
        num_negative = self.neg_to_pos_ratio * foreground.sum(1, keepdim=True)
        negative_loss = cls_loss.clone()
        negative_loss[foreground] = -float("inf")
        rank = negative_loss.argsort(1, descending=True).argsort(1)
        background = rank < num_negative.clamp(min=self.min_negatives)

        num_foreground = max(1, int(foreground.sum()))
        classification = cls_loss[foreground].sum() + cls_loss[background].sum()
        losses["classification"] = classification / num_foreground
        return losses


def read_label(image_path: Path) -> str:
    """Return the YOLO label text of a frame.

    The label of `images/<name>.jpg` is `labels/<name>.txt`. A frame without a
    label file has no boxes.
    """
    label_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
    return label_path.read_text() if label_path.exists() else ""


class YoloDataset(Dataset):
    """Frames and boxes from a folder in the YOLO format."""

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

        rows = [
            [float(v) for v in line.split()] for line in read_label(path).splitlines()
        ]
        # Each row is the class and the box `x_center y_center width height`.
        values = torch.tensor(rows, dtype=torch.float32).reshape(-1, 5)

        scale = torch.tensor([width, height, width, height])
        boxes = box_convert(values[:, 1:] * scale, "cxcywh", "xyxy")
        labels = values[:, 0].long() + 1  # Label 0 is the background.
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
            if index % negative_stride == 0 or read_label(path).strip()
        ]
        n_train = len(paths) - round(len(paths) * val_fraction)
        train += paths[:n_train]
        val += paths[n_train:]
    return train, val


def build_model(min_negatives: int = 0) -> nn.Module:
    """Build an SSDLite detector with COCO weights and a new class head.

    Args:
        min_negatives: Minimum number of negative anchors for each frame in the
            training loss of `MinNegativesSSD`. The prediction does not use it.
    """
    # torchmetrics MeanAveragePrecision uses at most 100 detections per frame.
    model = ssdlite320_mobilenet_v3_large(
        weights=SSDLite320_MobileNet_V3_Large_Weights.COCO_V1, detections_per_img=100
    )
    model.head.classification_head = SSDLiteClassificationHead(
        in_channels=det_utils.retrieve_out_channels(
            model.backbone, model.transform.fixed_size
        ),
        num_anchors=model.anchor_generator.num_anchors_per_location(),
        num_classes=NUM_CLASSES,
        # The same norm layer as in the torchvision SSDLite builder.
        norm_layer=partial(nn.BatchNorm2d, eps=0.001, momentum=0.03),
    )
    model.__class__ = MinNegativesSSD
    model.min_negatives = min_negatives
    return model
