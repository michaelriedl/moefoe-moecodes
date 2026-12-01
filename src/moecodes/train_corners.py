"""Entry point for the corner model training."""

import json
import logging
from pathlib import Path

import hydra
import kagglehub
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader

from moecodes.code_dataset import (
    CornerDataset,
    load_codes,
    load_samples,
    split_sightings,
    val_sightings,
)
from moecodes.config import CornerTrainConfig
from moecodes.reader_models import build_corner_model

log = logging.getLogger(__name__)


@torch.no_grad()
def corner_error(model: nn.Module, loader: DataLoader, device: str) -> float:
    """Compute the mean distance between the predicted and the labeled corners.

    Returns:
        The mean corner error as a fraction of the crop size.
    """
    model.eval()
    errors = []
    for images, corners in loader:
        preds = model(images.to(device)).cpu()
        errors.append((preds - corners).view(-1, 4, 2).norm(dim=2).flatten())
    return torch.cat(errors).mean().item()


def train(config: CornerTrainConfig, dataset_dir: Path, out_dir: Path) -> None:
    """Train the corner model and save `model.pt` and `info.json`.

    Args:
        config: Training configuration.
        dataset_dir: Folder with one `<video_id>` folder for each video.
        out_dir: Folder for the output files.
    """
    val, dropped = val_sightings(load_codes(dataset_dir), config.val_fraction)
    train_samples, val_samples = split_sightings(
        load_samples(dataset_dir), val, dropped
    )
    log.info(
        "%d training polygons, %d validation polygons",
        len(train_samples),
        len(val_samples),
    )

    train_set = CornerDataset(
        train_samples,
        config.input_size,
        config.margin,
        augment=True,
        max_rotation_degrees=config.max_rotation_degrees,
        max_scale=config.max_scale,
        max_shift=config.max_shift,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    val_loader = DataLoader(
        CornerDataset(val_samples, config.input_size, config.margin, augment=False),
        batch_size=config.batch_size,
        num_workers=config.num_workers,
    )

    model = build_corner_model().to(config.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.epochs)
    # The loss works in crop pixels: quadratic below 1 pixel, linear above.
    loss_fn = nn.SmoothL1Loss()

    for epoch in range(config.epochs):
        model.train()
        for images, corners in train_loader:
            preds = model(images.to(config.device))
            loss = loss_fn(
                preds * config.input_size, corners.to(config.device) * config.input_size
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
        error = corner_error(model, val_loader, config.device) * config.input_size
        log.info(
            "epoch %d: loss %.4f, mean corner error %.2f crop pixels",
            epoch + 1,
            loss.item(),
            error,
        )

    torch.save(model.state_dict(), out_dir / "model.pt")
    (out_dir / "info.json").write_text(json.dumps(train_set.info, indent=2))
    log.info("Saved the weights and the info file to %s", out_dir)


@hydra.main(version_base=None, config_path="configs", config_name="train_corners")
def main(cfg: DictConfig) -> None:
    """Train the corner model on the Kaggle dataset."""
    config = CornerTrainConfig.model_validate(OmegaConf.to_container(cfg, resolve=True))
    dataset_dir = Path(kagglehub.dataset_download(config.kaggle_dataset))
    train(config, dataset_dir, Path(HydraConfig.get().runtime.output_dir))


if __name__ == "__main__":
    main()
