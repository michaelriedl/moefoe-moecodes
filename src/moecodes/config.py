"""Pydantic models that validate the Hydra configurations."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, PositiveFloat, PositiveInt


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


class TrainConfig(BaseModel):
    """Configuration for the detector training.

    Attributes:
        data_dir: Folder with the `images` and `labels` folders in the YOLO format.
        val_fraction: Share of the frames, taken from the end of the video, for
            validation.
        epochs: Number of passes over the training frames.
        batch_size: Number of frames in one training step.
        learning_rate: Start learning rate of the SGD optimizer.
        device: PyTorch device for the training, for example `cuda` or `cpu`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    data_dir: Path
    val_fraction: float = Field(gt=0, lt=1)
    epochs: PositiveInt
    batch_size: PositiveInt
    learning_rate: PositiveFloat
    device: str
