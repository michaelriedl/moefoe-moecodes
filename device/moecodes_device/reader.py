"""Pre-processing, post-processing and voting of the PP-OCRv5 code reader.

The text detector finds the text lines in a card crop. The recognizer reads
each line. The vote turns the reads of a sighting into one code.
"""

import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Characters of a code in each dash-separated group, for example `J7N-HGWV-DG9-TXJ`.
CODE_GROUPS = (3, 4, 3, 3)
CODE_LENGTH = 13
# Characters of a code. Codes have no vowels and no characters that look like others.
CODE_ALPHABET = frozenset("24679BCDGHJKLMNPQRTVWXYZ")

# Maximum value of a `uint8` pixel.
PIXEL_MAX = 255.0
# Normalization of the detector input, in the BGR channel order as PaddleOCR does it.
DET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
DET_STD = np.array([0.229, 0.224, 0.225], np.float32)
# The recognizer input maps the pixel range 0-1 to -1-1: (x - mean) / std.
REC_MEAN = 0.5
REC_STD = 0.5
# Values of the PaddleOCR DB post-processing of PP-OCRv5.
DB_THRESH = 0.3
DB_BOX_THRESH = 0.6
DB_UNCLIP_RATIO = 1.5
DB_MIN_SIZE = 3
# PaddleOCR turns a text line by 90 degrees when it is this much taller than wide.
TALL_RATIO = 1.5


def card_crop(frame: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """Cut the box `(x1, y1, x2, y2)` out of the frame, clipped to the frame."""
    height, width = frame.shape[:2]
    x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
    x2, y2 = min(width, int(box[2])), min(height, int(box[3]))
    return frame[y1 : max(y1 + 1, y2), x1 : max(x1 + 1, x2)]


def det_input(image: np.ndarray, size: int) -> Tuple[np.ndarray, float]:
    """Make the detector input of a BGR image.

    The longer side of the image becomes `size`. The rest of the square input is 0.

    Returns:
        The input `(1, 3, size, size)` and the scale from image to input pixels.
    """
    height, width = image.shape[:2]
    scale = size / max(height, width)
    new_width = min(size, max(1, round(width * scale)))
    new_height = min(size, max(1, round(height * scale)))
    resized = cv2.resize(image, (new_width, new_height)).astype(np.float32)
    x = np.zeros((1, 3, size, size), np.float32)
    x[0, :, :new_height, :new_width] = (
        (resized / PIXEL_MAX - DET_MEAN) / DET_STD
    ).transpose(2, 0, 1)
    return x, scale


def order_points(points: np.ndarray) -> np.ndarray:
    """Put the 4 corners of a box in the PaddleOCR order: top-left first, clockwise."""
    by_x = sorted(points.tolist(), key=lambda p: p[0])
    left = sorted(by_x[:2], key=lambda p: p[1])
    right = sorted(by_x[2:], key=lambda p: p[1])
    return np.array([left[0], right[0], right[1], left[1]], np.float32)


def text_boxes(prob_map: np.ndarray, scale: float) -> List[np.ndarray]:
    """Find the text line boxes in the detector output.

    Args:
        prob_map: Text probability of each input pixel, with the shape `(size, size)`.
        scale: Scale from image to input pixels.

    Returns:
        The 4 corners of each box in image pixels, in the order of `order_points`.
    """
    bitmap = (prob_map > DB_THRESH).astype(np.uint8)
    # OpenCV 3 gives 3 values and OpenCV 4 gives 2, so take the contours from the end.
    contours = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]
    boxes = []
    for contour in contours:
        rect = cv2.minAreaRect(contour)
        if min(rect[1]) < DB_MIN_SIZE:
            continue
        points = cv2.boxPoints(rect)
        x1, y1 = np.floor(points.min(axis=0)).astype(int)
        x2, y2 = np.ceil(points.max(axis=0)).astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(prob_map.shape[1] - 1, x2), min(prob_map.shape[0] - 1, y2)
        # The box score is the mean probability inside the box.
        mask = np.zeros((y2 - y1 + 1, x2 - x1 + 1), np.uint8)
        cv2.fillPoly(mask, [(points - [x1, y1]).astype(np.int32)], 1)
        if cv2.mean(prob_map[y1 : y2 + 1, x1 : x2 + 1], mask)[0] < DB_BOX_THRESH:
            continue
        # Expand each side by the DB unclip distance.
        (cx, cy), (w, h), angle = rect
        distance = w * h * DB_UNCLIP_RATIO / (2 * (w + h))
        size = (w + 2 * distance, h + 2 * distance)
        if min(size) < DB_MIN_SIZE + 2:
            continue
        boxes.append(order_points(cv2.boxPoints(((cx, cy), size, angle)) / scale))
    return boxes


def warp_box(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Cut out one text line box and make it straight.

    A tall line turns by 90 degrees. Upside-down text stays upside down.
    """
    width = int(
        max(
            np.linalg.norm(points[0] - points[1]), np.linalg.norm(points[2] - points[3])
        )
    )
    height = int(
        max(
            np.linalg.norm(points[0] - points[3]), np.linalg.norm(points[1] - points[2])
        )
    )
    width, height = max(1, width), max(1, height)
    target = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    matrix = cv2.getPerspectiveTransform(points.astype(np.float32), target)
    line = cv2.warpPerspective(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if height / width >= TALL_RATIO:
        line = np.ascontiguousarray(np.rot90(line))
    return line


def rec_input(line: np.ndarray, height: int, width: int) -> np.ndarray:
    """Make the recognizer input `(1, 3, height, width)` of a BGR text line.

    The line keeps its aspect ratio up to `width`. The rest of the input is 0.
    """
    new_width = min(
        width, max(1, int(math.ceil(height * line.shape[1] / line.shape[0])))
    )
    resized = cv2.resize(line, (new_width, height)).astype(np.float32)
    x = np.zeros((1, 3, height, width), np.float32)
    x[0, :, :, :new_width] = ((resized / PIXEL_MAX - REC_MEAN) / REC_STD).transpose(
        2, 0, 1
    )
    return x


def ctc_decode(probs: np.ndarray, keys: Sequence[str]) -> Tuple[str, np.ndarray]:
    """Decode `(time, classes)` probabilities with the greedy CTC method.

    Class 0 is the blank. Class `i + 1` is `keys[i]`.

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
            text.append(keys[cls - 1])
            char_probs.append(float(prob))
        previous = cls
    return "".join(text), np.array(char_probs, np.float64)


def normalize_code(text: str) -> Optional[str]:
    """Keep only the ASCII letters and digits in upper case.

    Returns:
        The 13 characters of a code without dashes, or None for other text or
        for a character that is not in `CODE_ALPHABET`.
    """
    chars = re.sub(r"[^A-Za-z0-9]", "", text).upper()
    if len(chars) != CODE_LENGTH or not set(chars) <= CODE_ALPHABET:
        return None
    return chars


def format_code(text: str) -> str:
    """Add the dashes of `CODE_GROUPS` to a code."""
    parts = []
    start = 0
    for size in CODE_GROUPS:
        parts.append(text[start : start + size])
        start += size
    return "-".join(parts)


def vote(reads: List[Tuple[str, float]]) -> Tuple[str, float, int]:
    """Combine the code reads of one sighting into one code.

    Args:
        reads: Pairs of a code from `normalize_code` and its read score.

    Returns:
        The formatted code with the largest score sum, its share of the total
        score sum as the confidence, and the number of reads.
    """
    totals: Dict[str, float] = {}
    for code, score in reads:
        totals[code] = totals.get(code, 0.0) + score
    if not totals:
        return "", 0.0, 0
    best = max(totals, key=lambda c: totals[c])
    return format_code(best), totals[best] / sum(totals.values()), len(reads)
