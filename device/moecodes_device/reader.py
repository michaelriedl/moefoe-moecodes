"""Geometry, CTC decoding and voting of the code reader.

The functions crop a card, straighten the code line and turn the model
output into one code.
"""

from typing import List, Tuple

import cv2
import numpy as np

# Characters of a code in each dash-separated group, for example `J7N-HGWV-DG9-TXJ`.
CODE_GROUPS = (3, 4, 3, 3)
CODE_LENGTH = 13

# Maximum value of a `uint8` pixel.
PIXEL_MAX = 255.0
# The strip input maps the pixel range 0-1 to -1-1: (x - mean) / std.
STRIP_MEAN = 0.5
STRIP_STD = 0.5


def crop_matrix(box: np.ndarray, margin: float, size: int) -> np.ndarray:
    """Make the matrix from frame pixels to the pixels of a square crop.

    Args:
        box: Box `(x1, y1, x2, y2)` in frame pixels.
        margin: Extra space on each side, as a fraction of the longer box side.
        size: Side of the crop in pixels.

    Returns:
        The `2x3` affine matrix. The crop center is the box center.
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    side = max(x2 - x1, y2 - y1) * (1 + 2 * margin)
    scale = size / side
    center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
    return np.array(
        [
            [scale, 0.0, size / 2 - scale * center_x],
            [0.0, scale, size / 2 - scale * center_y],
        ]
    )


def apply_crop(frame: np.ndarray, matrix: np.ndarray, size: int) -> np.ndarray:
    """Cut a square crop from a frame. Pixels outside the frame are black."""
    return cv2.warpAffine(
        frame,
        matrix,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def crop_to_frame(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Map `(4, 2)` crop points to frame points."""
    inverse = cv2.invertAffineTransform(matrix)
    mapped = cv2.transform(points.astype(np.float64)[np.newaxis], inverse)
    return mapped[0]


def warp_strip(
    frame: np.ndarray, corners: np.ndarray, strip_size: Tuple[int, int]
) -> np.ndarray:
    """Straighten the code line to a grayscale strip.

    Args:
        frame: BGR frame.
        corners: `(4, 2)` corners in frame pixels. Corner 0 goes to the strip
            top-left. The other corners follow clockwise.
        strip_size: Strip `(height, width)`.

    Returns:
        The `uint8` strip. A degenerate quadrilateral gives a black strip.
    """
    height, width = strip_size
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    target = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        np.float32,
    )
    try:
        matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
        if not np.all(np.isfinite(matrix)):
            raise cv2.error("degenerate quadrilateral")
        return cv2.warpPerspective(
            gray, matrix, (width, height), flags=cv2.INTER_LINEAR
        )
    except cv2.error:
        return np.zeros((height, width), np.uint8)


def strip_input(strip: np.ndarray) -> np.ndarray:
    """Change a strip to the model input with the shape `(1, 1, height, width)`."""
    x = (strip.astype(np.float32) / PIXEL_MAX - STRIP_MEAN) / STRIP_STD
    return x[np.newaxis, np.newaxis].astype(np.float32)


def ctc_decode(probs: np.ndarray, alphabet: str) -> Tuple[str, np.ndarray]:
    """Decode `(time, classes)` probabilities with the greedy CTC method.

    Class 0 is the blank. Class `i + 1` is `alphabet[i]`.

    Returns:
        The text and the probability of each character. This is the largest
        probability of the time steps that merge into the character.
    """
    classes = probs.argmax(axis=1)
    best = probs.max(axis=1)
    text = []  # type: List[str]
    char_probs = []  # type: List[float]
    previous = 0
    for cls, prob in zip(classes, best):
        if cls == 0:
            previous = 0
            continue
        if cls == previous:
            char_probs[-1] = max(char_probs[-1], float(prob))
        else:
            text.append(alphabet[cls - 1])
            char_probs.append(float(prob))
        previous = cls
    return "".join(text), np.array(char_probs, np.float64)


def format_code(text: str) -> str:
    """Add the dashes of `CODE_GROUPS` to a code."""
    parts = []
    start = 0
    for size in CODE_GROUPS:
        parts.append(text[start : start + size])
        start += size
    return "-".join(parts)


def vote(reads: List[Tuple[str, np.ndarray]]) -> Tuple[str, float, int]:
    """Combine the reads of one sighting into one code.

    Only reads with `CODE_LENGTH` characters count. At each position, the
    character with the largest sum of probabilities wins.

    Returns:
        The formatted code, the confidence and the number of valid reads. The
        confidence is the mean winning share of the probability sum.
    """
    valid = [(t, p) for t, p in reads if len(t) == CODE_LENGTH]
    if not valid:
        return "", 0.0, 0
    text = []
    shares = []
    for i in range(CODE_LENGTH):
        sums = {}  # type: dict
        for t, p in valid:
            sums[t[i]] = sums.get(t[i], 0.0) + float(p[i])
        winner = max(sums, key=lambda c: sums[c])
        text.append(winner)
        shares.append(sums[winner] / sum(sums.values()))
    return format_code("".join(text)), float(np.mean(shares)), len(valid)
