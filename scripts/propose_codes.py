# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["paddleocr", "paddlepaddle", "opencv-python-headless"]
# ///
"""Propose the code of each sighting with PaddleOCR.

Read `detections.csv` and the frames in `<video_out_dir>`, the output of
`scripts/detect_onnx.py`. Write `proposed_codes.csv` and one contact sheet per
sighting in `sheets/`. Check and correct `proposed_codes.csv` by hand. A sighting
without a read gets `kind=unreadable`.

Usage:
    uv run --script scripts/propose_codes.py data/codes/<video_id>
"""

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

# A sheet shows at most this number of crops, so that it stays easy to read.
MAX_SHEET_CROPS = 8
# Fixed height in pixels of each crop on a sheet.
SHEET_CROP_HEIGHT = 240
# Height in pixels of the text strip above the crops.
SHEET_TEXT_HEIGHT = 40
# Bottom-left corner of the label text in pixels.
SHEET_TEXT_ORIGIN = (8, 28)
SHEET_TEXT_SCALE = 0.8
# White text in BGR order.
SHEET_TEXT_COLOR = (255, 255, 255)
SHEET_TEXT_THICKNESS = 2
# A code has 13 letters and digits, in the groups 3-4-3-3.
CODE_LENGTH = 13
CODE_GROUPS = (3, 4, 3, 3)
FIELDS = ["video_id", "sighting", "kind", "code", "proposal", "proposal_score"]


def normalize_code(text: str) -> str | None:
    """Turn OCR text into a code with dashes.

    Args:
        text: Text read from a card.

    Returns:
        The code like `J7N-HGWV-DG9-TXJ`, or None without 13 letters and digits.
    """
    chars = re.sub(r"[^A-Za-z0-9]", "", text).upper()
    if len(chars) != CODE_LENGTH:
        return None
    groups = []
    start = 0
    for size in CODE_GROUPS:
        groups.append(chars[start : start + size])
        start += size
    return "-".join(groups)


def pick_code(reads: list[tuple[str, float]]) -> tuple[str, float]:
    """Pick the code with the highest sum of scores.

    Args:
        reads: Pairs of a normalized code and its score.

    Returns:
        The picked code and its score sum, or an empty code and 0.0 without reads.
    """
    totals: dict[str, float] = defaultdict(float)
    for code, score in reads:
        totals[code] += score
    if not totals:
        return "", 0.0
    code = max(totals, key=lambda c: totals[c])
    return code, round(totals[code], 6)


def read_crop(ocr, crop: np.ndarray) -> list[tuple[str, float]]:
    """Read the normalized codes in one crop.

    The function tries each text line and the join of all text lines.
    """
    reads = []
    for result in ocr.predict(crop):
        texts, scores = result["rec_texts"], result["rec_scores"]
        candidates = list(zip(texts, scores, strict=True))
        if texts:
            candidates.append(("".join(texts), min(scores)))
        for text, score in candidates:
            code = normalize_code(text)
            if code:
                reads.append((code, float(score)))
    return reads


def make_sheet(crops: list[np.ndarray], label: str) -> np.ndarray:
    """Tile crops in one row below a line of text."""
    tiles = []
    for crop in crops[:MAX_SHEET_CROPS]:
        scale = SHEET_CROP_HEIGHT / crop.shape[0]
        width = max(1, round(crop.shape[1] * scale))
        tiles.append(cv2.resize(crop, (width, SHEET_CROP_HEIGHT)))
    row = np.hstack(tiles)
    strip = np.zeros((SHEET_TEXT_HEIGHT, row.shape[1], 3), np.uint8)
    cv2.putText(
        strip,
        label,
        SHEET_TEXT_ORIGIN,
        cv2.FONT_HERSHEY_SIMPLEX,
        SHEET_TEXT_SCALE,
        SHEET_TEXT_COLOR,
        SHEET_TEXT_THICKNESS,
    )
    return np.vstack([strip, row])


def main(out_dir: Path) -> None:
    """Write `proposed_codes.csv` and the contact sheets for one video folder."""
    from paddleocr import PaddleOCR  # ty: ignore[import-not-found]

    # The oneDNN backend of PaddlePaddle 3 fails on CPU, so it stays off.
    # The mobile models are about ten times faster than the default models on CPU.
    ocr = PaddleOCR(
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name="PP-OCRv5_mobile_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=True,
        enable_mkldnn=False,
    )
    with open(out_dir / "detections.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    sightings: dict[tuple[str, int], list[dict[str, str]]] = {}
    for row in rows:
        sightings.setdefault((row["video_id"], int(row["sighting"])), []).append(row)

    (out_dir / "sheets").mkdir(exist_ok=True)
    output = []
    for (video_id, sighting), boxes in sightings.items():
        crops = []
        reads: list[tuple[str, float]] = []
        for box in boxes:
            path = out_dir / "frames" / f"{video_id}_{int(box['frame']):06d}.jpg"
            frame = cv2.imread(str(path))
            if frame is None:
                raise FileNotFoundError(path)
            height, width = frame.shape[:2]
            x1, y1 = max(0, int(float(box["x1"]))), max(0, int(float(box["y1"])))
            x2 = min(width, int(float(box["x2"])))
            y2 = min(height, int(float(box["y2"])))
            if x2 <= x1 or y2 <= y1:
                continue
            crop = frame[y1:y2, x1:x2]
            crops.append(crop)
            reads += read_crop(ocr, crop)
        code, score = pick_code(reads)
        kind = "code" if code else "unreadable"
        output.append(
            {
                "video_id": video_id,
                "sighting": sighting,
                "kind": kind,
                "code": code,
                "proposal": code,
                "proposal_score": score,
            }
        )
        if crops:
            sheet = make_sheet(crops, f"{sighting}: {code or 'unreadable'}")
            cv2.imwrite(str(out_dir / "sheets" / f"{sighting}.jpg"), sheet)
        print(f"sighting {sighting}: {kind} {code}", flush=True)

    with open(out_dir / "proposed_codes.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
