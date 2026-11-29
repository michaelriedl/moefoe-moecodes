"""Entry point for the ONNX export of the detector for the Jetson Nano."""

import json
import logging
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from torch import Tensor, nn
from torchvision.models.detection.image_list import ImageList
from torchvision.models.detection.ssd import SSD

from moecodes.config import ExportConfig
from moecodes.detection import build_model

log = logging.getLogger(__name__)


class HeadOutputs(nn.Module):
    """The backbone and the head of an SSD model, without the post-processing."""

    def __init__(self, model: SSD) -> None:
        """Initialize the module with the parts of a trained SSD model."""
        super().__init__()
        self.backbone = model.backbone
        self.head = model.head

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor]:
        """Return the class logits and the box offsets for each anchor."""
        outputs = self.head(list(self.backbone(image).values()))
        return outputs["cls_logits"], outputs["bbox_regression"]


def export(model: SSD, out_dir: Path, opset: int) -> None:
    """Write the files that the device needs to run the detector.

    Args:
        model: SSD model in evaluation mode.
        out_dir: Folder for `model.onnx`, `anchors.npy` and `model.json`.
        opset: ONNX opset version.

    Raises:
        ValueError: If the model has no fixed input size.
    """
    if model.transform.fixed_size is None:
        raise ValueError("The ONNX export needs a model with a fixed input size.")
    height, width = model.transform.fixed_size
    image = torch.zeros(1, 3, height, width)
    torch.onnx.export(
        HeadOutputs(model).eval(),
        (image,),
        str(out_dir / "model.onnx"),
        opset_version=opset,
        input_names=["image"],
        output_names=["cls_logits", "bbox_regression"],
        dynamo=False,
    )

    with torch.no_grad():
        features = list(model.backbone(image).values())
        anchors = model.anchor_generator(ImageList(image, [(height, width)]), features)
    np.save(out_dir / "anchors.npy", anchors[0].numpy())

    info = {
        "input_size": [height, width],
        "image_mean": model.transform.image_mean,
        "image_std": model.transform.image_std,
        "box_coder_weights": list(model.box_coder.weights),
        "bbox_xform_clip": model.box_coder.bbox_xform_clip,
        "score_thresh": model.score_thresh,
        "nms_thresh": model.nms_thresh,
        "topk_candidates": model.topk_candidates,
        "detections_per_img": model.detections_per_img,
    }
    (out_dir / "model.json").write_text(json.dumps(info, indent=2))


@hydra.main(version_base=None, config_path="configs", config_name="export")
def main(cfg: DictConfig) -> None:
    """Export the trained detector to the Hydra output folder."""
    config = ExportConfig.model_validate(OmegaConf.to_container(cfg, resolve=True))
    model = build_model()
    model.load_state_dict(torch.load(config.weights, map_location="cpu"))
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    export(model.eval(), out_dir, config.opset)
    log.info("Saved the export files to %s", out_dir)


if __name__ == "__main__":
    main()
