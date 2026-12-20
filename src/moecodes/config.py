"""Pydantic models that validate the Hydra configurations."""

from pathlib import Path

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
)


class DataConfig(BaseModel):
    """Configuration for the data pipeline.

    Attributes:
        videos_dir: Folder for the downloaded videos.
        frames_dir: Folder with one `<video_id>/images` folder for each video.
        videos: YouTube URLs of the card opening videos.
        max_height: Maximum video height in pixels for the download.
        frame_stride: Number of video frames between two extracted frames.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    videos_dir: Path
    frames_dir: Path
    videos: list[HttpUrl]
    max_height: PositiveInt
    frame_stride: PositiveInt


class ChannelConfig(BaseModel):
    """Configuration for the video list of a channel.

    Attributes:
        channel_url: YouTube URL of the channel.
        output: CSV file for the video list.
        include: Title terms that make a video relevant.
        exclude: Title terms that make a video not relevant. They win over `include`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    channel_url: HttpUrl
    output: Path
    include: list[str]
    exclude: list[str]


class TrainConfig(BaseModel):
    """Configuration for the detector training.

    Attributes:
        kaggle_dataset: Kaggle handle of the labeled frames, with a version. The
            dataset has one `<video_id>/images` and `<video_id>/labels` folder
            for each video, in the YOLO format.
        val_fraction: Share of the frames, taken from the end of each video, for
            validation.
        positive_fraction: Share of the frames with a code card in each epoch.
        flip_probability: Probability of a horizontal flip of a training frame.
        rotate_probability: Probability of a 180 degree rotation of a training
            frame.
        epochs: Number of epochs. Each epoch draws as many frames as the
            training set has.
        batch_size: Number of frames in one training step.
        learning_rate: Start learning rate of the SGD optimizer.
        momentum: Momentum of the SGD optimizer.
        weight_decay: Weight decay of the SGD optimizer.
        min_negatives: Minimum number of negative anchors for each frame in the
            classification loss.
        num_workers: Number of processes that load the frames.
        device: PyTorch device for the training, for example `cuda` or `cpu`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kaggle_dataset: str
    val_fraction: float = Field(gt=0, lt=1)
    positive_fraction: float = Field(gt=0, lt=1)
    flip_probability: float = Field(ge=0, le=1)
    rotate_probability: float = Field(ge=0, le=1)
    epochs: PositiveInt
    batch_size: PositiveInt
    learning_rate: PositiveFloat
    momentum: float = Field(ge=0, lt=1)
    weight_decay: NonNegativeFloat
    min_negatives: NonNegativeInt
    num_workers: NonNegativeInt
    device: str


class PrelabelConfig(BaseModel):
    """Configuration for the pre-labels.

    Attributes:
        frames_dir: Folder with one `<video_id>/images` folder for each video.
        video_id: YouTube ID of the video to pre-label.
        weights: Path of the trained detector weights.
        score_threshold: Minimum score of a predicted box.
        batch_size: Number of frames in one prediction step.
        device: PyTorch device for the prediction, for example `cuda` or `cpu`.
        out_path: Path of the zip file for the CVAT import.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    frames_dir: Path
    video_id: str
    weights: Path
    score_threshold: float = Field(ge=0, le=1)
    batch_size: PositiveInt
    device: str
    out_path: Path


class ExportConfig(BaseModel):
    """Configuration for the ONNX export of the detector.

    Attributes:
        weights: Path of the trained detector weights.
        opset: ONNX opset version.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    weights: Path
    opset: PositiveInt
