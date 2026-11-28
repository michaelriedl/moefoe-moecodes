"""Entry point for the data pipeline."""

import hydra
from omegaconf import DictConfig, OmegaConf

from moecodes.config import DataConfig
from moecodes.kaggle import import_kaggle
from moecodes.video import download_videos, extract_frames


@hydra.main(version_base=None, config_path="configs", config_name="data")
def main(cfg: DictConfig) -> None:
    """Validate the data configuration and run the data pipeline."""
    config = DataConfig.model_validate(OmegaConf.to_container(cfg, resolve=True))
    import_kaggle(config.kaggle_dataset, config.data_dir / "kaggle")

    video_dir = config.data_dir / "videos"
    download_videos(config.videos, video_dir, config.max_height)
    for video_path in sorted(video_dir.iterdir()):
        extract_frames(video_path, config.data_dir / "frames", config.frame_stride)


if __name__ == "__main__":
    main()
