from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pydantic import BaseModel

import moecodes
from moecodes.config import (
    CornerPrelabelConfig,
    CornerTrainConfig,
    DataConfig,
    ExportConfig,
    PrelabelConfig,
    ReaderExportConfig,
    ReaderTrainConfig,
    TrainConfig,
)

CONFIG_DIR = Path(moecodes.__file__).parent / "configs"


def load[T: BaseModel](name: str, model: type[T], overrides: list[str]) -> T:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(config_name=name, overrides=overrides)
    return model.model_validate(OmegaConf.to_container(cfg, resolve=True))


@pytest.mark.parametrize(
    ("name", "model", "overrides"),
    [
        ("data", DataConfig, []),
        ("train", TrainConfig, []),
        ("train_corners", CornerTrainConfig, ["kaggle_dataset=owner/dataset"]),
        ("train_reader", ReaderTrainConfig, ["kaggle_dataset=owner/dataset"]),
        ("prelabel", PrelabelConfig, ["weights=model.pt", "video_id=abc"]),
        (
            "prelabel_corners",
            CornerPrelabelConfig,
            ["video_dir=v", "corner_dir=c", "out_path=o.zip"],
        ),
        ("export", ExportConfig, ["weights=model.pt"]),
        (
            "export_reader",
            ReaderExportConfig,
            ["corner_dir=corners", "reader_dir=reader"],
        ),
    ],
)
def test_default_config_is_valid(name, model, overrides):
    load(name, model, overrides)
