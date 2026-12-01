"""SSDLite model for the code card detector."""

from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.models.detection import _utils as det_utils
from torchvision.models.detection.ssd import SSD
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead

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


def load_model(weights: Path) -> MinNegativesSSD:
    """Build the detector and load trained weights on the CPU."""
    model = build_model()
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model
