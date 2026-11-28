"""Pydantic models that validate the Hydra configurations."""

from pathlib import Path

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
)


class DataConfig(BaseModel):
    """Configuration for the data pipeline.

    Attributes:
        data_dir: Root folder for the videos and the frames.
        videos: YouTube URLs of the card opening videos to pre-label.
        max_height: Maximum video height in pixels for the download.
        frame_stride: Number of video frames between two extracted frames.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    data_dir: Path
    videos: list[HttpUrl]
    max_height: PositiveInt
    frame_stride: PositiveInt


class TrainConfig(BaseModel):
    """Configuration for the detector training.

    Attributes:
        kaggle_dataset: Kaggle handle of the labeled frames, with a version. The
            dataset has one `<video_id>/images` and `<video_id>/labels` folder
            for each video, in the YOLO format.
        negative_stride: Number of video frames between two used frames without
            a code card.
        val_fraction: Share of the frames, taken from the end of each video, for
            validation.
        epochs: Number of passes over the training frames.
        batch_size: Number of frames in one training step.
        learning_rate: Start learning rate of the SGD optimizer.
        device: PyTorch device for the training, for example `cuda` or `cpu`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kaggle_dataset: str
    negative_stride: PositiveInt
    val_fraction: float = Field(gt=0, lt=1)
    epochs: PositiveInt
    batch_size: PositiveInt
    learning_rate: PositiveFloat
    device: str


class PrelabelConfig(BaseModel):
    """Configuration for the pre-labels.

    Attributes:
        frames_dir: Folder with one `<video_id>/images` folder for each video.
        weights: Path of the trained detector weights.
        score_threshold: Minimum score of a predicted box.
        negative_ratio: Number of frames without a box to export for each frame
            with a box.
        batch_size: Number of frames in one prediction step.
        device: PyTorch device for the prediction, for example `cuda` or `cpu`.
        out_path: Path of the zip file for the CVAT import.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    frames_dir: Path
    weights: Path
    score_threshold: float = Field(ge=0, le=1)
    negative_ratio: NonNegativeFloat
    batch_size: PositiveInt
    device: str
    out_path: Path
