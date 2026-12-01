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


class CornerTrainConfig(BaseModel):
    """Configuration for the corner model training.

    Attributes:
        kaggle_dataset: Kaggle handle of the code reader dataset, with a version.
            The dataset has one `<video_id>` folder for each video.
        val_fraction: Share of the sightings, taken from the end of each video,
            for validation.
        input_size: Side of the square card crop in pixels.
        margin: Extra space on each side of the card box, as a fraction of the
            longer box side.
        max_rotation_degrees: Largest rotation angle of the augmentation.
        max_scale: Largest relative change of the scale of the augmentation.
        max_shift: Largest shift of the augmentation, as a fraction of the crop
            size.
        epochs: Number of epochs.
        batch_size: Number of crops in one training step.
        learning_rate: Start learning rate of the AdamW optimizer.
        weight_decay: Weight decay of the AdamW optimizer.
        num_workers: Number of processes that load the crops.
        device: PyTorch device for the training, for example `cuda` or `cpu`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kaggle_dataset: str
    val_fraction: float = Field(gt=0, lt=1)
    input_size: PositiveInt
    margin: NonNegativeFloat
    max_rotation_degrees: float = Field(ge=0, le=180)
    max_scale: float = Field(ge=0, lt=1)
    max_shift: NonNegativeFloat
    epochs: PositiveInt
    batch_size: PositiveInt
    learning_rate: PositiveFloat
    weight_decay: NonNegativeFloat
    num_workers: NonNegativeInt
    device: str


class ReaderTrainConfig(BaseModel):
    """Configuration for the recognizer training.

    Attributes:
        kaggle_dataset: Kaggle handle of the code reader dataset, with a version.
            The dataset has one `<video_id>` folder for each video.
        val_fraction: Share of the sightings, taken from the end of each video,
            for validation.
        strip_size: Strip `(height, width)` in pixels. The height must be a
            multiple of 16.
        alphabet: Characters of the codes.
        font_path: Path of the font of the synthetic strips.
        corner_jitter: Largest corner offset of the augmentation, as a fraction
            of the line height.
        synthetic_fraction: Probability that a training strip is synthetic.
        epochs: Number of epochs.
        batch_size: Number of strips in one training step.
        learning_rate: Start learning rate of the AdamW optimizer.
        weight_decay: Weight decay of the AdamW optimizer.
        num_workers: Number of processes that load the strips.
        device: PyTorch device for the training, for example `cuda` or `cpu`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kaggle_dataset: str
    val_fraction: float = Field(gt=0, lt=1)
    strip_size: tuple[PositiveInt, PositiveInt]
    alphabet: str = Field(min_length=1)
    font_path: Path
    corner_jitter: NonNegativeFloat
    synthetic_fraction: float = Field(ge=0, le=1)
    epochs: PositiveInt
    batch_size: PositiveInt
    learning_rate: PositiveFloat
    weight_decay: NonNegativeFloat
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


class CornerPrelabelConfig(BaseModel):
    """Configuration for the code line polygon pre-labels.

    Attributes:
        video_dir: Detector output folder. It has `frames` and `detections.csv`.
        corner_dir: Corner training output folder. It has `model.pt` and `info.json`.
        device: PyTorch device for the prediction, for example `cuda` or `cpu`.
        out_path: Path of the zip file for the CVAT import.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    video_dir: Path
    corner_dir: Path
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


class ReaderExportConfig(BaseModel):
    """Configuration for the ONNX export of the code reader.

    Attributes:
        corner_dir: Output folder of the corner model training.
        reader_dir: Output folder of the recognizer training.
        opset: ONNX opset version.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    corner_dir: Path
    reader_dir: Path
    opset: PositiveInt
