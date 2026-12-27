"""Pre-processing and SSD post-processing of the detector in NumPy.

The functions copy the torchvision SSDLite pre-processing and post-processing,
so that the device gets the same boxes from the same model outputs.
"""

from typing import Callable, List, Tuple

import cv2
import numpy as np

# Maximum value of a `uint8` pixel.
PIXEL_MAX = 255.0


def preprocess(frame: np.ndarray, info: dict) -> np.ndarray:
    """Change a video frame to the model input.

    Args:
        frame: BGR frame with the shape `(height, width, 3)`.
        info: Model values from `model.json`.

    Returns:
        The normalized RGB image with the shape `(1, 3, height, width)` of the
        model input.
    """
    height, width = info["input_size"]
    image = cv2.resize(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )
    image = image.astype(np.float32) / PIXEL_MAX
    image = (image - np.float32(info["image_mean"])) / np.float32(info["image_std"])
    return image.transpose(2, 0, 1)[np.newaxis]


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Remove the boxes that overlap a box with a higher score.

    Args:
        boxes: Boxes in `xyxy` format.
        scores: Score of each box.
        iou_threshold: A box with an IoU above this value with a kept box is
            removed.

    Returns:
        The indices of the kept boxes, highest score first.
    """
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        x1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        intersection = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        # Two zero-area boxes give 0 / 0 = NaN. Like torchvision, keep the box.
        with np.errstate(invalid="ignore"):
            iou = intersection / (areas[i] + areas[rest] - intersection)
        order = rest[~(iou > iou_threshold)]
    return np.array(keep, dtype=np.int64)


def decode_boxes(
    rel_codes: np.ndarray, anchors: np.ndarray, weights: list, xform_clip: float
) -> np.ndarray:
    """Change the box offsets of the model to `xyxy` boxes.

    Args:
        rel_codes: Box offsets `(dx, dy, dw, dh)` for each anchor.
        anchors: Anchors in `xyxy` format.
        weights: Weights of the box coder.
        xform_clip: Maximum value of `dw` and `dh`.
    """
    widths = anchors[:, 2] - anchors[:, 0]
    heights = anchors[:, 3] - anchors[:, 1]
    ctr_x = anchors[:, 0] + 0.5 * widths
    ctr_y = anchors[:, 1] + 0.5 * heights

    wx, wy, ww, wh = weights
    dx = rel_codes[:, 0] / wx
    dy = rel_codes[:, 1] / wy
    dw = np.minimum(rel_codes[:, 2] / ww, xform_clip)
    dh = np.minimum(rel_codes[:, 3] / wh, xform_clip)

    pred_ctr_x = dx * widths + ctr_x
    pred_ctr_y = dy * heights + ctr_y
    half_w = 0.5 * np.exp(dw) * widths
    half_h = 0.5 * np.exp(dh) * heights
    return np.stack(
        [
            pred_ctr_x - half_w,
            pred_ctr_y - half_h,
            pred_ctr_x + half_w,
            pred_ctr_y + half_h,
        ],
        axis=1,
    )


def make_detect(
    engine: Callable[[np.ndarray], List[np.ndarray]],
    anchors: np.ndarray,
    info: dict,
    score_threshold: float,
) -> Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Make a function that finds the code card boxes in a BGR frame.

    Args:
        engine: Function that gives `cls_logits` and `bbox_regression` of one
            input, without the batch dimension.
        anchors: Anchor boxes of the export.
        info: Model information of the export.
        score_threshold: Minimum score of a box.

    Returns:
        A function of a frame that gives the boxes and their scores.
    """

    def detect(frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        cls_logits, bbox_regression = engine(preprocess(frame, info))
        return postprocess(
            cls_logits, bbox_regression, anchors, info, score_threshold, frame.shape[:2]
        )

    return detect


def postprocess(
    cls_logits: np.ndarray,
    bbox_regression: np.ndarray,
    anchors: np.ndarray,
    info: dict,
    score_threshold: float,
    frame_size: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Change the model outputs of one frame to code card boxes.

    Args:
        cls_logits: Class logits with the shape `(anchors, 2)`.
        bbox_regression: Box offsets with the shape `(anchors, 4)`.
        anchors: Anchors in `xyxy` pixels of the model input.
        info: Model values from `model.json`.
        score_threshold: Minimum score of a box (the score must be above it).
        frame_size: Height and width of the frame.

    Returns:
        The boxes in `xyxy` pixels of the frame and their scores.
    """
    logits = cls_logits - cls_logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    scores = probabilities[:, 1]  # Column 0 is the background.

    height, width = info["input_size"]
    boxes = decode_boxes(
        bbox_regression, anchors, info["box_coder_weights"], info["bbox_xform_clip"]
    )
    boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, width)
    boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, height)

    keep = np.nonzero(scores > score_threshold)[0]
    keep = keep[np.argsort(-scores[keep], kind="stable")][: info["topk_candidates"]]
    boxes, scores = boxes[keep], scores[keep]

    keep = nms(boxes, scores, info["nms_thresh"])[: info["detections_per_img"]]
    boxes, scores = boxes[keep], scores[keep]

    frame_height, frame_width = frame_size
    boxes[:, 0::2] *= frame_width / width
    boxes[:, 1::2] *= frame_height / height
    return boxes, scores
