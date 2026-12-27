"""Decode the QR code of a code card with libzbar.

The QR code holds the code as text, for example `KDW-KH26-Q6Y-TWC`. The binding
uses ctypes, so the Nano needs only the `libzbar0` package of JetPack.
"""

import ctypes
import ctypes.util
from typing import Callable, Optional

import cv2
import numpy as np

from moecodes_device.reader import card_crop, normalize_code

# The zbar image format of 8-bit gray pixels, as a FourCC value.
Y800 = ord("Y") | ord("8") << 8 | ord("0") << 16 | ord("0") << 24
# The zbar symbol type of a QR code, and the configuration value that enables a type.
ZBAR_QRCODE = 64
ZBAR_CFG_ENABLE = 0


def make_read_qr(
    width: int, padding: float
) -> Callable[[np.ndarray, np.ndarray], Optional[str]]:
    """Make a function that reads the code in the QR code of a card box.

    Args:
        width: Width in pixels of the card crop for the decoder.
        padding: Added space on each side of the box, as a part of its size.

    Returns:
        A function of a BGR frame and a box `(x1, y1, x2, y2)` in frame pixels.
        It gives the 13 characters of the code, or None.

    Raises:
        OSError: If libzbar is not installed.
    """
    lib = ctypes.CDLL(ctypes.util.find_library("zbar") or "libzbar.so.0")
    p = ctypes.c_void_p
    for name, restype, argtypes in [
        ("zbar_image_scanner_create", p, []),
        ("zbar_image_scanner_set_config", ctypes.c_int, [p] + [ctypes.c_int] * 3),
        ("zbar_image_create", p, []),
        ("zbar_image_destroy", None, [p]),
        ("zbar_image_set_format", None, [p, ctypes.c_ulong]),
        ("zbar_image_set_size", None, [p, ctypes.c_uint, ctypes.c_uint]),
        ("zbar_image_set_data", None, [p, p, ctypes.c_ulong, p]),
        ("zbar_scan_image", ctypes.c_int, [p, p]),
        ("zbar_image_first_symbol", p, [p]),
        ("zbar_symbol_next", p, [p]),
        ("zbar_symbol_get_data", ctypes.c_char_p, [p]),
    ]:
        function = getattr(lib, name)
        function.restype = restype
        function.argtypes = argtypes
    scanner = lib.zbar_image_scanner_create()
    # Symbol type 0 sets the value for all types. Thus only QR codes stay enabled.
    lib.zbar_image_scanner_set_config(scanner, 0, ZBAR_CFG_ENABLE, 0)
    lib.zbar_image_scanner_set_config(scanner, ZBAR_QRCODE, ZBAR_CFG_ENABLE, 1)

    def read_qr(frame: np.ndarray, box: np.ndarray) -> Optional[str]:
        pad_x = (box[2] - box[0]) * padding
        pad_y = (box[3] - box[1]) * padding
        crop = card_crop(
            frame, (box[0] - pad_x, box[1] - pad_y, box[2] + pad_x, box[3] + pad_y)
        )
        height = max(1, round(crop.shape[0] * width / crop.shape[1]))
        gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (width, height))
        data = gray.tobytes()
        image = lib.zbar_image_create()
        lib.zbar_image_set_format(image, Y800)
        lib.zbar_image_set_size(image, width, height)
        lib.zbar_image_set_data(image, data, len(data), None)
        code = None
        if lib.zbar_scan_image(scanner, image) > 0:
            symbol = lib.zbar_image_first_symbol(image)
            while symbol and code is None:
                text = lib.zbar_symbol_get_data(symbol).decode("utf-8", "replace")
                code = normalize_code(text)
                symbol = lib.zbar_symbol_next(symbol)
        lib.zbar_image_destroy(image)
        return code

    return read_qr
