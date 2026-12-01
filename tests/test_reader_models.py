import torch

from moecodes.reader_models import build_recognizer


def test_recognizer_gives_enough_time_steps_for_a_code():
    logits = build_recognizer(37, (32, 192))(torch.zeros(2, 1, 32, 192))
    assert logits.shape[0] == 2 and logits.shape[2] == 37
    assert logits.shape[1] >= 2 * 13  # CTC needs room for repeats and blanks.
