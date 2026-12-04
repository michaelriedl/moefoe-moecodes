"""Check the proposed codes of one video in a local web app.

Run `scripts/propose_codes.py` first. The app shows the card crops of each
sighting next to the proposed code. Each answer goes into `proposed_codes.csv`
at once, with `checked=true`, so you can stop and continue later.

Usage:
    uv run python scripts/review_codes.py data/codes/<video_id> [--host H] [--port P]
"""

import argparse
import csv
import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from moecodes.codes import check_row

CODES_FILE = "proposed_codes.csv"
# Fixed JPEG quality of the crops that the page shows.
JPEG_QUALITY = 90
PAGE = (Path(__file__).parent / "review_codes.html").read_text()


def load_rows(path: Path) -> list[dict[str, str]]:
    """Read the code rows. A file without the `checked` column gets `checked=false`."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row.setdefault("checked", "false")
    return rows


def save_answer(path: Path, sighting: int, kind: str, code: str) -> None:
    """Write the answer for one sighting and mark it checked.

    Raises:
        ValueError: If the answer breaks the code rules or the sighting does not exist.
    """
    check_row(kind, code)
    rows = load_rows(path)
    matches = [row for row in rows if int(row["sighting"]) == sighting]
    if not matches:
        raise ValueError(f"No sighting {sighting}.")
    matches[0].update(kind=kind, code=code, checked="true")
    # Replace the file in one step, so a crash leaves no half-written file.
    with tempfile.NamedTemporaryFile(
        "w", newline="", dir=path.parent, delete=False, suffix=".tmp"
    ) as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(f.name, path)


def card_crop(frame: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    """Cut the box out of the frame. The box is clipped to the frame."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(width, int(x2)), min(height, int(y2))
    return frame[y1 : max(y1 + 1, y2), x1 : max(x1 + 1, x2)]


def make_handler(video_dir: Path) -> type[BaseHTTPRequestHandler]:
    """Make the request handler for one video folder."""
    codes_path = video_dir / CODES_FILE
    with open(video_dir / "detections.csv", newline="") as f:
        boxes = list(csv.DictReader(f))

    class Handler(BaseHTTPRequestHandler):
        def send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status: int, data: object) -> None:
            self.send(status, json.dumps(data).encode(), "application/json")

        def do_GET(self) -> None:
            if self.path == "/":
                self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/sightings":
                crops: dict[str, list[int]] = {}
                for index, box in enumerate(boxes):
                    crops.setdefault(box["sighting"], []).append(index)
                rows = load_rows(codes_path)
                for row in rows:
                    row["crops"] = crops.get(row["sighting"], [])  # ty: ignore[invalid-assignment]
                self.send_json(200, rows)
            elif self.path.startswith("/crop/") and self.path.endswith(".jpg"):
                box = boxes[int(self.path[len("/crop/") : -len(".jpg")])]
                name = f"{box['video_id']}_{int(box['frame']):06d}.jpg"
                frame = cv2.imread(str(video_dir / "frames" / name))
                if frame is None:
                    self.send(404, b"", "text/plain")
                    return
                xyxy = (
                    float(box["x1"]),
                    float(box["y1"]),
                    float(box["x2"]),
                    float(box["y2"]),
                )
                crop = card_crop(frame, xyxy)
                _, jpeg = cv2.imencode(
                    ".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
                )
                self.send(200, jpeg.tobytes(), "image/jpeg")
            else:
                self.send(404, b"", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/api/answer":
                self.send(404, b"", "text/plain")
                return
            answer = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                save_answer(
                    codes_path, int(answer["sighting"]), answer["kind"], answer["code"]
                )
            except ValueError as error:
                self.send_json(400, {"error": str(error)})
                return
            self.send_json(200, {"ok": True})

    return Handler


def main() -> None:
    """Serve the review app for one video folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video_dir", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.video_dir))
    print(f"Open http://{args.host}:{args.port}/ and press Ctrl+C to stop.", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
