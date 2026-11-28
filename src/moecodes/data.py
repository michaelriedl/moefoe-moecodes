"""Entry point for the data pipeline."""

import hydra
from omegaconf import DictConfig, OmegaConf

from moecodes.config import DataConfig


@hydra.main(version_base=None, config_path="configs", config_name="data")
def main(cfg: DictConfig) -> None:
    """Validate the data configuration and print it."""
    config = DataConfig.model_validate(OmegaConf.to_container(cfg, resolve=True))
    print(config.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
