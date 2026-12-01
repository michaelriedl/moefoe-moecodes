import torch

from moecodes.model import build_model


def test_frame_without_code_card_adds_classification_loss():
    model = build_model(min_negatives=30).train()
    target = {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}

    losses = model([torch.rand(3, 64, 64)] * 2, [target] * 2)

    assert losses["classification"] > 0
