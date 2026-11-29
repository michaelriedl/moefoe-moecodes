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


def sample_weights(image_paths: list[Path], positive_fraction: float) -> list[float]:
    """Return sampling weights that give a fixed share of frames with a code card.

    Args:
        image_paths: Paths of the frames.
        positive_fraction: Share of the frames with a code card in the samples.

    Returns:
        One weight for each frame. The weights of the frames with a code card
        add up to `positive_fraction`, and the other weights add up to the rest.

    Raises:
        ValueError: If the frames do not include both kinds of frames.
    """
    positive = [bool(read_label(path).strip()) for path in image_paths]
    n_positive = sum(positive)
    n_negative = len(positive) - n_positive
    if not n_positive or not n_negative:
        raise ValueError("The frames must include frames with and without a code card.")
    return [
        positive_fraction / n_positive if p else (1 - positive_fraction) / n_negative
        for p in positive
    ]


def flip(image: Tensor, boxes: Tensor, dims: tuple[int, ...]) -> tuple[Tensor, Tensor]:
    """Flip a frame and its pixel `xyxy` boxes along the given image dimensions.

    Args:
        image: Frame with the shape `(channels, height, width)`.
        boxes: Boxes in pixel `xyxy` format.
        dims: Image dimensions to flip: 2 is horizontal and 1 is vertical.
    """
    _, height, width = image.shape
    boxes = boxes.clone()
    if 2 in dims:
        boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
    if 1 in dims:
        boxes[:, [1, 3]] = height - boxes[:, [3, 1]]
    return image.flip(dims), boxes


class YoloDataset(Dataset):
    """Frames and boxes from a folder in the YOLO format."""

    def __init__(
        self,
        image_paths: list[Path],
        flip_probability: float = 0.0,
        rotate_probability: float = 0.0,
    ) -> None:
        """Initialize the dataset.

        Args:
            image_paths: Paths of the frames in an `images` folder.
            flip_probability: Probability of a horizontal flip of a frame.
            rotate_probability: Probability of a 180 degree rotation of a frame.
        """
        self.image_paths = image_paths
        self.flip_probability = flip_probability
        self.rotate_probability = rotate_probability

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
        if torch.rand(1).item() < self.flip_probability:
            image, boxes = flip(image, boxes, (2,))
        if torch.rand(1).item() < self.rotate_probability:
            image, boxes = flip(image, boxes, (1, 2))
        return image, {"boxes": boxes, "labels": labels}


def split_frames(data_dir: Path, val_fraction: float) -> tuple[list[Path], list[Path]]:
    """Split the frames into a training set and a validation set.

    The frames next to each other in a video are almost the same, so the split
    keeps the order of the frames: the validation set is the end of each video
    and does not overlap the training set.

    Args:
        data_dir: Folder with one `<video_id>/images` and `<video_id>/labels`
            folder for each video.
        val_fraction: Share of the frames of each video for validation.

    Returns:
        The training frames and the validation frames.
    """
    train, val = [], []
    for image_dir in sorted(data_dir.glob("*/images")):
        paths = sorted(image_dir.glob("*.jpg"))
        n_train = len(paths) - round(len(paths) * val_fraction)
        train += paths[:n_train]
        val += paths[n_train:]
    return train, val


def build_model(min_negatives: int = 0) -> MinNegativesSSD:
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
