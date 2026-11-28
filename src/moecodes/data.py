"""Entry point for the data pipeline."""

import hydra
from omegaconf import DictConfig, OmegaConf

from moecodes.config import DataConfig
from moecodes.kaggle import import_kaggle


@hydra.main(version_base=None, config_path="configs", config_name="data")
def main(cfg: DictConfig) -> None:
    """Validate the data configuration and run the data pipeline."""
    config = DataConfig.model_validate(OmegaConf.to_container(cfg, resolve=True))
    import_kaggle(config.kaggle_dataset, config.data_dir / "kaggle")


if __name__ == "__main__":
    main()
