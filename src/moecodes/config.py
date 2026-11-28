"""Pydantic models that validate the Hydra configurations."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, HttpUrl, PositiveInt


class DataConfig(BaseModel):
    """Configuration for the data pipeline.

    Attributes:
        data_dir: Root folder for the videos, the frames and the labels.
        videos: YouTube URLs of the card opening videos.
        frame_stride: Number of video frames between two extracted frames.
        kaggle_dataset: Kaggle slug of the labeled bootstrap dataset.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    data_dir: Path
    videos: list[HttpUrl]
    frame_stride: PositiveInt
    kaggle_dataset: str
