import numpy as np
import pytest

from moecodes_device.reader import (
    align_partial,
    card_crop,
    ctc_decode,
    normalize_code,
    text_boxes,
    vote,
    warp_box,
)


def test_card_crop_clips_the_box_to_the_frame():
    frame = np.zeros((100, 200, 3), np.uint8)
    assert card_crop(frame, [-10.0, 50.0, 150.0, 300.0]).shape == (50, 150, 3)


def test_text_boxes_finds_a_line_and_expands_it_to_image_pixels():
    prob_map = np.zeros((100, 100), np.float32)
    prob_map[40:50, 20:80] = 0.9  # A line 60 wide and 10 high in input pixels.
    boxes = text_boxes(prob_map, 0.5)
    assert len(boxes) == 1
    # The DB unclip distance of a 60 x 10 box is 60 * 10 * 1.5 / 140 = 6.4 pixels.
    (x1, y1), y2 = boxes[0].min(axis=0), boxes[0].max(axis=0)[1]
    assert x1 == pytest.approx((20 - 6.4) / 0.5, abs=3)
    assert y2 == pytest.approx((49 + 6.4) / 0.5, abs=3)
    assert tuple(boxes[0][0]) == (x1, y1)  # The top-left corner comes first.


def test_text_boxes_skips_a_weak_line():
    prob_map = np.zeros((100, 100), np.float32)
    prob_map[40:50, 20:80] = 0.4
    assert text_boxes(prob_map, 1.0) == []


def test_warp_box_turns_a_tall_line():
    points = np.array([[10, 10], [20, 10], [20, 60], [10, 60]], np.float32)
    assert warp_box(np.zeros((80, 80, 3), np.uint8), points).shape == (10, 50, 3)


def test_ctc_decode_merges_repeats_and_removes_blanks():
    keys = ["A", "B"]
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
    text, char_probs = ctc_decode(probs, keys)
    assert text == "AAB"
    np.testing.assert_allclose(char_probs, [0.8, 0.6, 0.7])


def test_normalize_code_keeps_13_ascii_letters_and_digits():
    assert normalize_code("j7n-HGWV-DG9-TXJ") == "J7NHGWVDG9TXJ"
    assert normalize_code("J7N-HGWV-DG9") is None
    assert normalize_code("J7N-HGWV-DG9-TXJ中") == "J7NHGWVDG9TXJ"


def test_normalize_code_refuses_characters_that_codes_do_not_use():
    assert normalize_code("FOR-BIDD-ENL-IGH") is None
    assert normalize_code("LJ0-2VMP-K46-969") is None


def test_vote_takes_the_largest_score_sum():
    reads = [("J7NHGWVDG9TXJ", 0.9), ("POKEMONCOMRED", 0.95), ("J7NHGWVDG9TXJ", 0.5)]
    assert vote(reads) == ("J7N-HGWV-DG9-TXJ", pytest.approx(1.4 / 2.35), 3)
    assert vote([]) == ("", 0.0, 0)


def test_align_partial_puts_the_hidden_characters_in_their_positions():
    assert align_partial("KXB-2TQ4-TGB-G.") == "KXB2TQ4TGBG??"
    assert align_partial("VH-Q9TX-HRI") is None  # I is not a code character.
    assert align_partial("VH-Q9TX-HRL") == "?VHQ9TXHRL???"


def test_align_partial_refuses_text_without_one_group_alignment():
    assert align_partial("KDW-KH") is None  # Fits more than one pair of groups.
    assert align_partial("2TQ4") is None  # One group is not enough.
    assert align_partial("Sun & Moon") is None
    assert align_partial("KXB2TQ4TGBG") is None


def test_vote_of_partial_reads_needs_half_of_the_reads_for_a_position():
    reads = [("KXB2TQ4TGBG??", 0.9), ("KXB2TQ4TGBG??", 0.8), ("KXB2TQ4TGBGJ?", 0.4)]
    assert vote(reads) == ("KXB-2TQ4-TGB-G??", 1.0, 3)


def test_vote_ignores_partial_reads_when_a_sighting_has_a_full_read():
    reads = [("J7NHGWVDG9TXJ", 0.5), ("J7NHGWVDG9T??", 0.9), ("J7NHGWVDG9T??", 0.9)]
    assert vote(reads) == ("J7N-HGWV-DG9-TXJ", 1.0, 1)
