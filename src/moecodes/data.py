"""Entry point for the data pipeline."""

import hydra
from omegaconf import DictConfig, OmegaConf

from moecodes.config import DataConfig
from moecodes.video import download_videos, extract_frames


@hydra.main(version_base=None, config_path="configs", config_name="data")
def main(cfg: DictConfig) -> None:
    """Validate the data configuration and run the data pipeline."""
    config = DataConfig.model_validate(OmegaConf.to_container(cfg, resolve=True))
    video_paths = download_videos(config.videos, config.videos_dir, config.max_height)
    for video_path in video_paths:
        extract_frames(video_path, config.frames_dir, config.frame_stride)


if __name__ == "__main__":
    main()
