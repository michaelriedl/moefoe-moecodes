"""Samples of the code reader: one card polygon with its box and its code."""

import csv
import logging
import random
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import torch
from moecodes_device.detector import preprocess
from moecodes_device.reader import apply_crop, crop_matrix, strip_input, warp_strip
from torch import Tensor
from torch.utils.data import Dataset

from moecodes.reader_models import IMAGE_MEAN, IMAGE_STD
from moecodes.synthetic import jitter_corners, random_code, render_strip

log = logging.getLogger(__name__)


class Sample(NamedTuple):
    """One labeled card polygon."""

    image_path: Path
    box: np.ndarray
    corners: np.ndarray
    readable: bool
    code: str
    video_id: str
    sighting: int


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def _strip(code: str) -> str:
    return code.replace("-", "")


def load_codes(dataset_dir: Path) -> list[dict[str, str]]:
    """Load the rows of the `codes.csv` files of all videos.

    Args:
        dataset_dir: Folder with one `<video_id>` folder for each video.
    """
    return [
        row
        for path in sorted(dataset_dir.glob("*/codes.csv"))
        for row in _read_csv(path)
    ]


def load_samples(dataset_dir: Path) -> list[Sample]:
    """Load one sample for each polygon of all videos.

    The box of a polygon is the box of its frame that contains the polygon
    center. A polygon without such a box is skipped.

    Args:
        dataset_dir: Folder with one `<video_id>` folder for each video.
    """
    samples = []
    for polygons_path in sorted(dataset_dir.glob("*/polygons.csv")):
        video_dir = polygons_path.parent
        video_id = video_dir.name
        detections = _read_csv(video_dir / "detections.csv")
        codes = {
            int(row["sighting"]): row
            for row in _read_csv(video_dir / "codes.csv")
            if row["kind"] == "code"
        }
        for row in _read_csv(polygons_path):
            frame = int(row["frame"])
            corners = np.array(
                [[float(row[f"x{i}"]), float(row[f"y{i}"])] for i in range(1, 5)]
            )
            cx, cy = corners.mean(axis=0)
            match = next(
                (
                    d
                    for d in detections
                    if int(d["frame"]) == frame
                    and float(d["x1"]) <= cx <= float(d["x2"])
                    and float(d["y1"]) <= cy <= float(d["y2"])
                ),
                None,
            )
            if match is None:
                log.warning(
                    "No box contains the polygon of frame %d in %s", frame, video_id
                )
                continue
            sighting = int(match["sighting"])
            samples.append(
                Sample(
                    image_path=video_dir / "images" / f"{video_id}_{frame:06d}.jpg",
                    box=np.array([float(match[k]) for k in ("x1", "y1", "x2", "y2")]),
                    corners=corners,
                    readable=row["readable"] == "1",
                    code=_strip(codes[sighting]["code"]) if sighting in codes else "",
                    video_id=video_id,
                    sighting=sighting,
                )
            )
    return samples


def val_sightings(
    codes: list[dict[str, str]], val_fraction: float
) -> tuple[set[tuple[str, int]], set[tuple[str, int]]]:
    """Choose the validation sightings.

    The validation sightings are the last sightings of each video. A validation
    sighting whose code also occurs in a training sighting is dropped.

    Args:
        codes: Rows of the `codes.csv` files of all videos.
        val_fraction: Share of the sightings of each video for validation.

    Returns:
        The validation sightings and the dropped sightings, as
        `(video_id, sighting)` pairs.
    """
    by_video: dict[str, list[int]] = {}
    for row in codes:
        by_video.setdefault(row["video_id"], []).append(int(row["sighting"]))
    val = set()
    for video_id, numbers in by_video.items():
        numbers = sorted(set(numbers))
        n_train = len(numbers) - round(len(numbers) * val_fraction)
        val |= {(video_id, n) for n in numbers[n_train:]}

    def code_of(row: dict[str, str]) -> str:
        return _strip(row["code"]) if row["kind"] == "code" else ""

    train_codes = {
        code_of(row)
        for row in codes
        if (row["video_id"], int(row["sighting"])) not in val
    } - {""}
    dropped = {
        (row["video_id"], int(row["sighting"]))
        for row in codes
        if (row["video_id"], int(row["sighting"])) in val
        and code_of(row) in train_codes
    }
    return val - dropped, dropped


def split_sightings(
    samples: list[Sample],
    val: set[tuple[str, int]],
    dropped: set[tuple[str, int]],
) -> tuple[list[Sample], list[Sample]]:
    """Split the samples into a training set and a validation set.

    A sample of a dropped sighting goes to neither set.

    Returns:
        The training samples and the validation samples.
    """
    train, val_samples = [], []
    for sample in samples:
        key = (sample.video_id, sample.sighting)
        if key in dropped:
            continue
        (val_samples if key in val else train).append(sample)
    return train, val_samples


# Photometric noise of the training crops. The ranges cover the blur, the light
# changes and the compression of the video frames.
BLUR_SIGMA_RANGE = (0.1, 1.5)  # Gaussian sigma in pixels.
MAX_BRIGHTNESS = 30  # Largest change of the pixel values.
JPEG_QUALITY_RANGE = (40, 95)


def random_affine(
    size: int, max_rotation_degrees: float, max_scale: float, max_shift: float
) -> np.ndarray:
    """Make a random `3x3` rotation, scale and shift around the crop center.

    Args:
        size: Side of the crop in pixels.
        max_rotation_degrees: Largest rotation angle.
        max_scale: Largest relative change of the scale.
        max_shift: Largest shift, as a fraction of the crop size.
    """
    angle = random.uniform(-max_rotation_degrees, max_rotation_degrees)
    scale = random.uniform(1 - max_scale, 1 + max_scale)
    shift_x, shift_y = (random.uniform(-max_shift, max_shift) * size for _ in "xy")
    matrix = np.eye(3)
    matrix[:2] = cv2.getRotationMatrix2D((size / 2, size / 2), angle, scale)
    matrix[:2, 2] += (shift_x, shift_y)
    return matrix


def add_noise(crop: np.ndarray) -> np.ndarray:
    """Add random blur, brightness and JPEG noise to a `uint8` crop."""
    crop = cv2.GaussianBlur(crop, (0, 0), random.uniform(*BLUR_SIGMA_RANGE))
    brightness = random.uniform(-MAX_BRIGHTNESS, MAX_BRIGHTNESS)
    crop = np.clip(crop.astype(np.float32) + brightness, 0, 255).astype(np.uint8)
    quality = random.randint(*JPEG_QUALITY_RANGE)
    _, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return np.asarray(cv2.imdecode(encoded, cv2.IMREAD_COLOR))


class CornerDataset(Dataset):
    """Card crops and the corners of their code line."""

    def __init__(
        self,
        samples: list[Sample],
        input_size: int,
        margin: float,
        augment: bool,
        max_rotation_degrees: float = 0.0,
        max_scale: float = 0.0,
        max_shift: float = 0.0,
    ) -> None:
        """Initialize the dataset.

        Args:
            samples: Samples with a card box and code line corners.
            input_size: Side of the square crop in pixels.
            margin: Extra space on each side of the box, as a fraction of the
                longer box side.
            augment: If true, add a random rotation, scale, shift and noise.
            max_rotation_degrees: Largest rotation angle of the augmentation.
            max_scale: Largest relative change of the scale of the augmentation.
            max_shift: Largest shift of the augmentation, as a fraction of the
                crop size.
        """
        self.samples = samples
        self.input_size = input_size
        self.margin = margin
        self.augment = augment
        self.max_rotation_degrees = max_rotation_degrees
        self.max_scale = max_scale
        self.max_shift = max_shift
        # The values that the device needs to make the same model input.
        self.info = {
            "input_size": [input_size, input_size],
            "margin": margin,
            "image_mean": IMAGE_MEAN,
            "image_std": IMAGE_STD,
        }

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        """Return a crop and its corners.

        Returns:
            The normalized crop with the shape `(3, size, size)`, and the 8
            corner values in reading order as fractions of the crop size.

        Raises:
            FileNotFoundError: If the frame cannot be read.
        """
        sample = self.samples[index]
        size = self.input_size
        matrix = np.eye(3)
        matrix[:2] = crop_matrix(sample.box, self.margin, size)
        if self.augment:
            matrix = (
                random_affine(
                    size, self.max_rotation_degrees, self.max_scale, self.max_shift
                )
                @ matrix
            )
        frame = cv2.imread(str(sample.image_path))
        if frame is None:
            raise FileNotFoundError(sample.image_path)
        crop = apply_crop(frame, matrix[:2], size)
        if self.augment:
            crop = add_noise(crop)
        corners = cv2.transform(sample.corners[np.newaxis], matrix[:2])[0] / size
        image = torch.from_numpy(preprocess(crop, self.info)[0])
        return image, torch.from_numpy(corners.astype(np.float32).reshape(-1))


class StripDataset(Dataset):
    """Strips of the code line and the class indices of their code."""

    def __init__(
        self,
        samples: list[Sample],
        strip_size: tuple[int, int],
        alphabet: str,
        corner_jitter: float,
        synthetic_fraction: float,
        font_path: Path,
        augment: bool,
    ) -> None:
        """Initialize the dataset with the readable samples that have a code.

        Args:
            samples: Samples with code line corners.
            strip_size: Strip `(height, width)`.
            alphabet: Characters of the codes. Class `i + 1` is `alphabet[i]`.
            corner_jitter: Largest corner offset, as a fraction of the line
                height.
            synthetic_fraction: Probability that an item is a synthetic strip.
            font_path: Path of the font of the synthetic strips.
            augment: If true, move the corners of the real strips by a random
                offset.
        """
        self.samples = [s for s in samples if s.readable and s.code]
        self.strip_size = strip_size
        self.alphabet = alphabet
        self.corner_jitter = corner_jitter
        self.synthetic_fraction = synthetic_fraction
        self.font_path = font_path
        self.augment = augment

    def __len__(self) -> int:
        """Return the number of real strips."""
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        """Return a strip and its target.

        Returns:
            The normalized strip with the shape `(1, h, w)`, and the class index
            of each code character.

        Raises:
            FileNotFoundError: If the frame cannot be read.
        """
        # A new generator without a seed gives each DataLoader worker other values.
        rng = np.random.default_rng()
        if rng.random() < self.synthetic_fraction:
            code = random_code(rng, self.alphabet)
            strip = render_strip(
                code, self.font_path, self.strip_size, rng, self.corner_jitter
            )
        else:
            sample = self.samples[index]
            code = sample.code
            frame = cv2.imread(str(sample.image_path))
            if frame is None:
                raise FileNotFoundError(sample.image_path)
            corners = sample.corners
            if self.augment:
                corners = jitter_corners(corners, self.corner_jitter, rng)
            strip = warp_strip(frame, corners, self.strip_size)
        target = [self.alphabet.index(c) + 1 for c in code]
        return torch.from_numpy(strip_input(strip)[0]), torch.tensor(target)


def collate_strips(batch: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, ...]:
    """Combine strips and targets into a batch for the CTC loss.

    Returns:
        The strips `(B, 1, h, w)`, the concatenated targets and the target
        lengths.
    """
    strips, targets = zip(*batch, strict=True)
    lengths = torch.tensor([len(t) for t in targets])
    return torch.stack(strips), torch.cat(targets), lengths
