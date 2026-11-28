"""Entry point for the pre-labels that go into CVAT."""

import logging
import random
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
    labels = prediction["labels"].cpu() - 1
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
    """Predict boxes for the extracted frames and export them for CVAT."""
    config = PrelabelConfig.model_validate(OmegaConf.to_container(cfg, resolve=True))
    model = build_model()
    model.load_state_dict(torch.load(config.weights, map_location="cpu"))
    model.to(config.device).eval()

    paths = sorted(config.frames_dir.glob("*/images/*.jpg"))
    dataset = YoloDataset(paths)
    positives: dict[Path, list[str]] = {}
    negatives: list[Path] = []
    with torch.no_grad():
        for batch in batched(range(len(paths)), config.batch_size):
            images = [dataset[i][0] for i in batch]
            preds = model([image.to(config.device) for image in images])
            for i, image, pred in zip(batch, images, preds, strict=True):
                keep = pred["scores"] >= config.score_threshold
                lines = to_yolo_lines(
                    {k: v[keep] for k, v in pred.items()},
                    image.shape[2],
                    image.shape[1],
                )
                if lines:
                    positives[paths[i]] = lines
                else:
                    negatives.append(paths[i])

    n_negatives = min(len(negatives), round(len(positives) * config.negative_ratio))
    sampled = random.Random(0).sample(negatives, n_negatives)
    export_cvat(positives | {path: [] for path in sorted(sampled)}, config.out_path)
    log.info(
        "%d frames: %d with boxes, %d of %d without boxes exported to %s",
        len(paths),
        len(positives),
        n_negatives,
        len(negatives),
        config.out_path,
    )


if __name__ == "__main__":
    main()
