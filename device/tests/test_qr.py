import cv2
import numpy as np
import pytest

from moecodes_device.qr import make_read_qr


@pytest.fixture
def read_qr():
    try:
        return make_read_qr(400, 0.05)
    except OSError:
        pytest.skip("libzbar is not installed")


def frame_with_qr(text):
    qr = cv2.QRCodeEncoder.create().encode(text)
    qr = cv2.resize(
        qr, (qr.shape[1] * 6, qr.shape[0] * 6), interpolation=cv2.INTER_NEAREST
    )
    frame = np.full((400, 500, 3), 255, np.uint8)
    frame[100 : 100 + qr.shape[0], 150 : 150 + qr.shape[1]] = qr[:, :, None]
    return frame, np.array([150, 100, 150 + qr.shape[1], 100 + qr.shape[0]], float)


def test_read_qr_gives_the_code_of_a_qr_payload(read_qr):
    assert read_qr(*frame_with_qr("KDW-KH26-Q6Y-TWC")) == "KDWKH26Q6YTWC"
    assert read_qr(*frame_with_qr("https://pokemon.com")) is None
