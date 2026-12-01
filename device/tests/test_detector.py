import numpy as np

from moecodes_device.detector import nms, preprocess

INFO = {"input_size": [4, 6], "image_mean": [0.5] * 3, "image_std": [0.5] * 3}


def test_preprocess_converts_bgr_to_normalized_rgb():
    frame = np.zeros((8, 12, 3), np.uint8)
    frame[..., 0] = 255  # Blue in BGR order.
    x = preprocess(frame, INFO)
    assert x.shape == (1, 3, 4, 6) and x.dtype == np.float32
    assert np.allclose(x[0, 2], 1.0) and np.allclose(x[0, 0], -1.0)


def test_nms_removes_overlapping_lower_score_box():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], np.float32)
    scores = np.array([0.6, 0.9, 0.5], np.float32)
    assert nms(boxes, scores, 0.5).tolist() == [1, 2]


def test_nms_keeps_zero_area_boxes_like_torchvision():
    boxes = np.array([[5, 5, 5, 5], [5, 5, 5, 5]], np.float32)
    scores = np.array([0.9, 0.8], np.float32)
    assert nms(boxes, scores, 0.5).tolist() == [0, 1]
