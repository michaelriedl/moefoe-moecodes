"""Synthetic strips of the code line with random codes."""

from pathlib import Path

import cv2
import numpy as np
from moecodes_device.reader import CODE_LENGTH, format_code
from PIL import Image, ImageDraw, ImageFont

# Font size in pixels of the rendered text. The warp scales it to the strip.
FONT_SIZE = 64
# Gray values of the card and the text. The card is light, the text is dark.
BACKGROUND_RANGE = (150, 255)
TEXT_RANGE = (0, 90)
# The noise covers the blur, the contrast, the sensor noise and the compression
# of the video frames.
BLUR_SIGMA_RANGE = (0.1, 1.2)  # Gaussian sigma in strip pixels.
CONTRAST_RANGE = (0.5, 1.0)  # Factor around the mean gray value.
NOISE_STD_RANGE = (0.0, 8.0)  # Gaussian noise in gray values.
JPEG_QUALITY_RANGE = (30, 95)


def random_code(rng: np.random.Generator, alphabet: str) -> str:
    """Make a random code of `CODE_LENGTH` characters without dashes."""
    return "".join(rng.choice(list(alphabet), CODE_LENGTH))


def jitter_corners(
    corners: np.ndarray, jitter: float, rng: np.random.Generator
) -> np.ndarray:
    """Move each of the `(4, 2)` corners by a random offset.

    The largest offset in x and in y is `jitter` times the line height. The line
    height is the mean length of the left and the right side.
    """
    height = (
        np.linalg.norm(corners[3] - corners[0])
        + np.linalg.norm(corners[2] - corners[1])
    ) / 2
    return corners + rng.uniform(-jitter, jitter, corners.shape) * height


def render_strip(
    code: str,
    font_path: Path,
    strip_size: tuple[int, int],
    rng: np.random.Generator,
    corner_jitter: float = 0.0,
) -> np.ndarray:
    """Render a code with dashes as a noisy strip, dark text on a light card.

    Args:
        code: Code without dashes.
        font_path: Path of a TrueType font.
        strip_size: Strip `(height, width)`.
        rng: Source of the random values.
        corner_jitter: Largest corner offset of the text box, as a fraction of
            the text height.

    Returns:
        The grayscale `uint8` strip.
    """
    font = ImageFont.truetype(str(font_path), FONT_SIZE)
    text = format_code(code)
    left, top, right, bottom = (int(v) for v in font.getbbox(text))
    # A margin of one text height lets the jittered corners stay on the card.
    margin = bottom - top
    background = int(rng.integers(*BACKGROUND_RANGE))
    image = Image.new(
        "L", (right - left + 2 * margin, bottom - top + 2 * margin), background
    )
    ImageDraw.Draw(image).text(
        (margin - left, margin - top),
        text,
        fill=int(rng.integers(*TEXT_RANGE)),
        font=font,
    )
    x1, y1 = margin, margin
    x2, y2 = margin + right - left, margin + bottom - top
    corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float64)
    corners = jitter_corners(corners, corner_jitter, rng)

    height, width = strip_size
    target = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        np.float32,
    )
    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    strip = cv2.warpPerspective(
        np.asarray(image),
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    strip = cv2.GaussianBlur(strip, (0, 0), rng.uniform(*BLUR_SIGMA_RANGE))
    values = strip.astype(np.float32)
    values = (values - values.mean()) * rng.uniform(*CONTRAST_RANGE) + values.mean()
    values += rng.normal(0, rng.uniform(*NOISE_STD_RANGE), values.shape)
    strip = np.clip(values, 0, 255).astype(np.uint8)
    quality = int(rng.integers(*JPEG_QUALITY_RANGE))
    _, encoded = cv2.imencode(".jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return np.asarray(cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE))
