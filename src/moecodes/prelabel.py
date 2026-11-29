"""Entry point for the pre-labels that go into CVAT."""

import logging
import zipfile
from itertools import batched
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch import Tensor
from torchvision.ops import box_convert

from moecodes.config import PrelabelConfig
from moecodes.detection import YoloDataset, build_model

log = logging.getLogger(__name__)

# The label name must match the label of the CVAT project.
CVAT_DATA_YAML = "path: ./\ntrain: train.txt\nnames:\n  0: code_card\n"


def to_yolo_lines(prediction: dict[str, Tensor], width: int, height: int) -> list[str]:
    """Convert the boxes of one prediction to YOLO label lines.

    Args:
        prediction: Model output with `boxes` in pixel `xyxy` format and `labels`.
        width: Frame width in pixels.
        height: Frame height in pixels.

    Returns:
        One `class x_center y_center width height` line for each box.
    """
    scale = torch.tensor([width, height, width, height])
    boxes = box_convert(prediction["boxes"].cpu(), "xyxy", "cxcywh") / scale
    labels = prediction["labels"].cpu() - 1  # Model label 0 is the background.
    return [
        f"{label} " + " ".join(f"{v:.6f}" for v in box)
        for label, box in zip(labels.tolist(), boxes.tolist(), strict=True)
    ]


def export_cvat(labels: dict[Path, list[str]], out_path: Path) -> None:
    """Write frames and labels to a zip file in the Ultralytics YOLO format.

    Args:
        labels: YOLO label lines for each frame. A frame without lines gets an
            empty label file.
        out_path: Path of the zip file.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w") as archive:
        archive.writestr("data.yaml", CVAT_DATA_YAML)
        archive.writestr(
            "train.txt", "".join(f"images/train/{p.name}\n" for p in labels)
        )
        for path, lines in labels.items():
            archive.write(path, f"images/train/{path.name}")
            text = "".join(f"{line}\n" for line in lines)
            archive.writestr(f"labels/train/{path.stem}.txt", text)


@hydra.main(version_base=None, config_path="configs", config_name="prelabel")
def main(cfg: DictConfig) -> None:
    """Predict boxes for all extracted frames of one video and export them for CVAT."""
    config = PrelabelConfig.model_validate(OmegaConf.to_container(cfg, resolve=True))
    model = build_model()
    model.load_state_dict(torch.load(config.weights, map_location="cpu"))
    model.to(config.device).eval()

    paths = sorted((config.data.frames_dir / config.video_id / "images").glob("*.jpg"))
    dataset = YoloDataset(paths)
    labels: dict[Path, list[str]] = {}
    with torch.no_grad():
        for batch in batched(range(len(paths)), config.batch_size):
            images = [dataset[i][0] for i in batch]
            preds = model([image.to(config.device) for image in images])
            for i, image, pred in zip(batch, images, preds, strict=True):
                keep = pred["scores"] >= config.score_threshold
                labels[paths[i]] = to_yolo_lines(
                    {k: v[keep] for k, v in pred.items()},
                    image.shape[2],
                    image.shape[1],
                )

    export_cvat(labels, config.out_path)
    n_frames_with_boxes = sum(1 for lines in labels.values() if lines)
    log.info(
        "%d frames, %d with boxes, exported to %s",
        len(paths),
        n_frames_with_boxes,
        config.out_path,
    )


if __name__ == "__main__":
    main()
