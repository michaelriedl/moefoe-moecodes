from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pydantic import ValidationError

import moecodes
from moecodes.config import DataConfig

CONFIG_DIR = Path(moecodes.__file__).parent / "configs"


def load(overrides: list[str]) -> DataConfig:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(config_name="data", overrides=overrides)
    return DataConfig.model_validate(OmegaConf.to_container(cfg, resolve=True))


def test_default_data_config_is_valid():
    assert load([]).frame_stride == 1


def test_invalid_data_config_fails():
    with pytest.raises(ValidationError):
        load(["frame_stride=0"])
