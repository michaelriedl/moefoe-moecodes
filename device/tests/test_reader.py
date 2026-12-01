import cv2
import numpy as np
import pytest

from moecodes_device.reader import (
    apply_crop,
    crop_matrix,
    crop_to_frame,
    ctc_decode,
    vote,
    warp_strip,
)


def test_crop_maps_box_center_to_crop_center_and_back():
    m = crop_matrix(np.array([100.0, 50.0, 300.0, 150.0]), 0.1, 160)
    center = cv2.transform(np.array([[[200.0, 100.0]]]), m)[0, 0]
    np.testing.assert_allclose(center, [80, 80], atol=1e-6)
    points = np.array([[1.0, 2.0], [150.0, 3.0], [140.0, 90.0], [5.0, 80.0]])
    back = cv2.transform(crop_to_frame(points, m)[np.newaxis], m)[0]
    np.testing.assert_allclose(back, points, atol=1e-4)


def test_crop_pads_a_box_at_the_frame_edge():
    frame = np.full((100, 100, 3), 255, np.uint8)
    crop = apply_crop(
        frame, crop_matrix(np.array([80.0, 80.0, 100.0, 100.0]), 0.1, 32), 32
    )
    assert (
        crop.shape == (32, 32, 3) and crop[-1, -1].sum() == 0 and crop[0, 0].sum() > 0
    )


def test_warp_turns_an_upside_down_line_upright():
    # The line spans x 20-180 and y 20-80, and its text is upside down. So the text
    # start (its top-left corner) is at the bottom-right of the line.
    frame = np.zeros((100, 200, 3), np.uint8)
    frame[70:80, 160:180] = 255  # Marker at the text start.
    corners = np.array([[180.0, 80.0], [20.0, 80.0], [20.0, 20.0], [180.0, 20.0]])
    strip = warp_strip(frame, corners, (32, 128))
    assert strip[1:4, 1:4].min() > 200 and strip[-4:-1, -4:-1].max() < 50


def test_warp_of_a_degenerate_quadrilateral_gives_a_strip():
    strip = warp_strip(
        np.zeros((50, 50, 3), np.uint8), np.full((4, 2), 10.0), (32, 128)
    )
    assert strip.shape == (32, 128)


def test_ctc_decode_merges_repeats_and_removes_blanks():
    alphabet = "AB"
    # Time steps: A A blank A B (classes: blank, A, B).
    probs = np.array(
        [
            [0.1, 0.8, 0.1],
            [0.2, 0.7, 0.1],
            [0.9, 0.05, 0.05],
            [0.1, 0.6, 0.3],
            [0.1, 0.2, 0.7],
        ]
    )
    text, char_probs = ctc_decode(probs, alphabet)
    assert text == "AAB"
    np.testing.assert_allclose(char_probs, [0.8, 0.6, 0.7])


def test_vote_weights_each_position_and_skips_invalid_reads():
    code, wrong = "J7NHGWVDG9TXJ", "J7NHGWVDG8TXJ"
    reads = [(code, np.full(13, 0.9)), (wrong, np.full(13, 0.5)), ("J7N", np.ones(3))]
    best, confidence, n = vote(reads)
    assert best == "J7N-HGWV-DG9-TXJ" and n == 2
    assert confidence == pytest.approx((12 + 0.9 / 1.4) / 13)
    assert vote([]) == ("", 0.0, 0)
