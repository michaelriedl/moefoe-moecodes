from pathlib import Path

import numpy as np

from moecodes.synthetic import render_strip

FONT = Path(__file__).parents[1] / "assets" / "fonts" / "FiraSans-Bold.ttf"


def test_render_strip_draws_dark_text_on_a_light_strip():
    strip = render_strip("J7NHGWVDG9TXJ", FONT, (32, 192), np.random.default_rng(0))
    assert strip.shape == (32, 192) and strip.dtype == np.uint8
    assert strip.min() < 100 < strip.mean()
