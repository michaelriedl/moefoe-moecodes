"""Entry point for the recognizer training."""

import json
import logging
from pathlib import Path

import hydra
import kagglehub
import torch
from hydra.core.hydra_config import HydraConfig
from moecodes_device.reader import ctc_decode
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader

from moecodes.code_dataset import (
    StripDataset,
    collate_strips,
    load_codes,
    load_samples,
    split_sightings,
    val_sightings,
)
from moecodes.config import ReaderTrainConfig
from moecodes.reader_models import build_recognizer

log = logging.getLogger(__name__)


@torch.no_grad()
def exact_read_share(
    model: nn.Module, loader: DataLoader, alphabet: str, device: str
) -> float:
    """Compute the share of strips whose decoded text is equal to the code."""
    model.eval()
    correct = total = 0
    for strips, targets, lengths in loader:
        probs = model(strips.to(device)).softmax(2).cpu().numpy()
        for p, target in zip(probs, targets.split(lengths.tolist()), strict=True):
            code = "".join(alphabet[i - 1] for i in target.tolist())
            correct += ctc_decode(p, alphabet)[0] == code
            total += 1
    return correct / total


def train(config: ReaderTrainConfig, dataset_dir: Path, out_dir: Path) -> None:
    """Train the recognizer and save `model.pt` and `info.json`.

    Args:
        config: Training configuration.
        dataset_dir: Folder with one `<video_id>` folder for each video.
        out_dir: Folder for the output files.
    """
    val, dropped = val_sightings(load_codes(dataset_dir), config.val_fraction)
    train_samples, val_samples = split_sightings(
        load_samples(dataset_dir), val, dropped
    )
    train_set = StripDataset(
        train_samples,
        config.strip_size,
        config.alphabet,
        config.corner_jitter,
        config.synthetic_fraction,
        config.font_path,
        augment=True,
    )
    val_set = StripDataset(
        val_samples,
        config.strip_size,
        config.alphabet,
        corner_jitter=0.0,
        synthetic_fraction=0.0,
        font_path=config.font_path,
        augment=False,
    )
    log.info("%d training strips, %d validation strips", len(train_set), len(val_set))
    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=collate_strips,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        collate_fn=collate_strips,
    )

    # Class 0 is the CTC blank.
    model = build_recognizer(len(config.alphabet) + 1, config.strip_size)
    model = model.to(config.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.epochs)
    loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    for epoch in range(config.epochs):
        model.train()
        for strips, targets, lengths in train_loader:
            log_probs = model(strips.to(config.device)).log_softmax(2).permute(1, 0, 2)
            input_lengths = torch.full((len(lengths),), log_probs.shape[0])
            loss = loss_fn(log_probs, targets, input_lengths, lengths)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
        share = exact_read_share(model, val_loader, config.alphabet, config.device)
        log.info("epoch %d: loss %.4f, exact reads %.3f", epoch + 1, loss.item(), share)

    torch.save(model.state_dict(), out_dir / "model.pt")
    info = {"strip_size": list(config.strip_size), "alphabet": config.alphabet}
    (out_dir / "info.json").write_text(json.dumps(info, indent=2))
    log.info("Saved the weights and the info file to %s", out_dir)


@hydra.main(version_base=None, config_path="configs", config_name="train_reader")
def main(cfg: DictConfig) -> None:
    """Train the recognizer on the Kaggle dataset."""
    config = ReaderTrainConfig.model_validate(OmegaConf.to_container(cfg, resolve=True))
    dataset_dir = Path(kagglehub.dataset_download(config.kaggle_dataset))
    train(config, dataset_dir, Path(HydraConfig.get().runtime.output_dir))


if __name__ == "__main__":
    main()
