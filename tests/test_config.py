from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pydantic import BaseModel, ValidationError

import moecodes
from moecodes.config import DataConfig, ExportConfig, PrelabelConfig, TrainConfig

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
        ("prelabel", PrelabelConfig, ["weights=model.pt", "video_id=abc"]),
        ("export", ExportConfig, ["weights=model.pt"]),
    ],
)
def test_default_config_is_valid(name, model, overrides):
    load(name, model, overrides)


def test_invalid_data_config_fails():
    with pytest.raises(ValidationError):
        load("data", DataConfig, ["frame_stride=0"])
