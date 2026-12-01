"""Read the code of a card box with the corner model and the recognizer."""

from typing import Callable, List, Tuple

import numpy as np

from moecodes_device.detector import preprocess
from moecodes_device.reader import (
    apply_crop,
    crop_matrix,
    crop_to_frame,
    ctc_decode,
    strip_input,
    warp_strip,
)

# An engine takes one input array with the batch dimension. It gives the output
# arrays without the batch dimension.
Engine = Callable[[np.ndarray], List[np.ndarray]]


def make_read_box(
    corner_engine: Engine, corner_info: dict, reader_engine: Engine, reader_info: dict
) -> Callable[[np.ndarray, np.ndarray], Tuple[str, np.ndarray]]:
    """Make a function that reads the code in one card box of a frame.

    Args:
        corner_engine: Engine of the corner model.
        corner_info: Values from `corners.json`.
        reader_engine: Engine of the recognizer.
        reader_info: Values from `reader.json`.

    Returns:
        A function of a BGR frame and a box `(x1, y1, x2, y2)` in frame pixels.
        It gives the text and the probability of each character.
    """
    size = corner_info["input_size"][0]
    strip_size = tuple(reader_info["strip_size"])

    def read_box(frame: np.ndarray, box: np.ndarray) -> Tuple[str, np.ndarray]:
        matrix = crop_matrix(box, corner_info["margin"], size)
        crop = apply_crop(frame, matrix, size)
        points = corner_engine(preprocess(crop, corner_info))[0].reshape(4, 2) * size
        corners = crop_to_frame(points, matrix)
        strip = warp_strip(frame, corners, strip_size)
        probs = reader_engine(strip_input(strip))[0]
        return ctc_decode(probs, reader_info["alphabet"])

    return read_box
