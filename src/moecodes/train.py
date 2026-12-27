"""Entry point for the detector training."""

import logging
from pathlib import Path

import hydra
import kagglehub
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.detection import MeanAveragePrecision

from moecodes.config import TrainConfig
from moecodes.dataset import YoloDataset, sample_weights, split_frames
from moecodes.model import build_model

log = logging.getLogger(__name__)


def collate(batch: list) -> tuple:
    """Keep the frames and the targets of a batch as separate tuples."""
    return tuple(zip(*batch, strict=True))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str) -> dict[str, float]:
    """Compute the mAP of the model on the frames of a loader.

    Returns:
        The mAP over the IoU thresholds 0.5 to 0.95, and the mAP at IoU 0.5.
    """
    model.eval()
    metric = MeanAveragePrecision()
    for images, targets in loader:
        preds = model([image.to(device) for image in images])
        metric.update([{k: v.cpu() for k, v in p.items()} for p in preds], targets)
    scores = metric.compute()
    return {"map": scores["map"].item(), "map_50": scores["map_50"].item()}


@hydra.main(version_base=None, config_path="configs", config_name="train")
def main(cfg: DictConfig) -> None:
    """Train the detector and save its weights in the Hydra output folder."""
    config = TrainConfig.model_validate(OmegaConf.to_container(cfg, resolve=True))
    data_dir = Path(kagglehub.dataset_download(config.kaggle_dataset))
    train_paths, val_paths = split_frames(data_dir, config.val_fraction)
    log.info(
        "%d training frames, %d validation frames", len(train_paths), len(val_paths)
    )

    sampler = WeightedRandomSampler(
        sample_weights(train_paths, config.positive_fraction), len(train_paths)
    )
    train_loader = DataLoader(
        YoloDataset(train_paths, config.flip_probability, config.rotate_probability),
        batch_size=config.batch_size,
        sampler=sampler,
        num_workers=config.num_workers,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        YoloDataset(val_paths),
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        collate_fn=collate,
    )

    model = build_model(config.min_negatives).to(config.device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.learning_rate,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.epochs)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    writer = SummaryWriter(output_dir)

    step = 0
    for epoch in range(config.epochs):
        model.train()
        writer.add_scalar("learning_rate", scheduler.get_last_lr()[0], epoch + 1)
        for images, targets in train_loader:
            images = [image.to(config.device) for image in images]
            targets = [{k: v.to(config.device) for k, v in t.items()} for t in targets]
            loss = sum(model(images, targets).values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1
            writer.add_scalar("loss", loss.item(), step)
        scheduler.step()
        scores = evaluate(model, val_loader, config.device)
        writer.add_scalar("val/mAP", scores["map"], epoch + 1)
        writer.add_scalar("val/mAP@0.5", scores["map_50"], epoch + 1)
        log.info(
            "epoch %d: loss %.4f, mAP %.3f, mAP@0.5 %.3f",
            epoch + 1,
            loss.item(),
            scores["map"],
            scores["map_50"],
        )

    writer.close()
    weights_path = output_dir / "model.pt"
    torch.save(model.state_dict(), weights_path)
    log.info("Saved the weights to %s", weights_path)


if __name__ == "__main__":
    main()
