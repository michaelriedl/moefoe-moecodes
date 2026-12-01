"""Entry point for the code line polygon pre-labels that go into CVAT."""

import csv
import json
import logging
import zipfile

import cv2
import hydra
import numpy as np
import torch
from moecodes_device.detector import preprocess
from moecodes_device.reader import apply_crop, crop_matrix, crop_to_frame
from omegaconf import DictConfig, OmegaConf

from moecodes.config import CornerPrelabelConfig
from moecodes.cvat import Polygon, write_polygons
from moecodes.reader_models import build_corner_model

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="configs", config_name="prelabel_corners")
def main(cfg: DictConfig) -> None:
    """Predict the code line corners of each detected box and export them for CVAT."""
    config = CornerPrelabelConfig.model_validate(
        OmegaConf.to_container(cfg, resolve=True)
    )
    info = json.loads((config.corner_dir / "info.json").read_text())
    model = build_corner_model(pretrained=False)
    model.load_state_dict(
        torch.load(config.corner_dir / "model.pt", map_location="cpu")
    )
    model.to(config.device).eval()
    size = info["input_size"][0]

    with open(config.video_dir / "detections.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    polygons: dict[str, list[Polygon]] = {}
    frame_size = (0, 0)
    for row in rows:
        name = f"{row['video_id']}_{int(row['frame']):06d}.jpg"
        frame = cv2.imread(str(config.video_dir / "frames" / name))
        if frame is None:
            raise OSError(f"OpenCV cannot read the frame {name}.")
        frame_size = frame.shape[:2]
        box = np.array([float(row[k]) for k in ("x1", "y1", "x2", "y2")])
        # Same crop and preprocessing as the device, see `make_read_box`.
        matrix = crop_matrix(box, info["margin"], size)
        image = torch.from_numpy(preprocess(apply_crop(frame, matrix, size), info))
        with torch.no_grad():
            output = model(image.to(config.device)).cpu().numpy()
        corners = crop_to_frame(output[0].reshape(4, 2) * size, matrix)
        polygons.setdefault(name, []).append((corners, False))

    config.out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(config.out_path, "w") as archive:
        archive.writestr("annotations.xml", write_polygons(polygons, frame_size))
    log.info("%d polygons, exported to %s", len(rows), config.out_path)


if __name__ == "__main__":
    main()
