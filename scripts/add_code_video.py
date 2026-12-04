"""Add the checked codes and polygons of one video to the code reader dataset folder.

Run `scripts/detect_onnx.py` and `scripts/propose_codes.py` first. Check
`proposed_codes.csv` in the input folder. Label the `code_line` polygons in CVAT
and export the task in the "CVAT for images 1.1" format. The script replaces
`<out_dir>/<video_id>` with `images/`, `detections.csv`, `codes.csv` (a copy of
`proposed_codes.csv`) and `polygons.csv`.

Usage:
    uv run python scripts/add_code_video.py <export.zip> data/codes/<video_id> \
        data/code-dataset/frames
    uvx --with six kaggle datasets version -p data/code-dataset -r zip -m <msg>
"""

import csv
import re
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

from moecodes import cvat

KINDS = {"code", "unreadable", "no_card"}
# A code has 13 letters and digits, in the groups 3-4-3-3.
CODE_PATTERN = re.compile(r"[A-Z0-9]{3}-[A-Z0-9]{4}-[A-Z0-9]{3}-[A-Z0-9]{3}")
FRAME_PATTERN = re.compile(r".+_(\d{6})\.jpg")
POLYGON_FIELDS = ["frame", "x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4", "readable"]


def check_codes(codes_path: Path) -> None:
    """Check the `kind` and the `code` of each row.

    Raises:
        ValueError: If a row has a wrong kind, a `code` row has no valid code,
            or another row has a code.
    """
    with open(codes_path, newline="") as f:
        for row in csv.DictReader(f):
            where = f"sighting {row['sighting']} in {codes_path}"
            if row["kind"] not in KINDS:
                raise ValueError(f"Wrong kind {row['kind']!r} for {where}.")
            if row["kind"] == "code" and not CODE_PATTERN.fullmatch(row["code"]):
                raise ValueError(f"Kind code without a valid code for {where}.")
            if row["kind"] != "code" and row["code"]:
                raise ValueError(f"Kind {row['kind']} with a code for {where}.")


def main(export_path: Path, input_dir: Path, out_dir: Path) -> None:
    """Write the checked data of one video in the dataset layout.

    Raises:
        ValueError: If the output folder is the input folder, if the codes are
            wrong, if a polygon matches no frame or has a bad frame name, or if
            `detections.csv` is missing.
    """
    video_dir = out_dir / input_dir.name
    if video_dir.resolve() == input_dir.resolve():
        raise ValueError(f"The output folder {video_dir} is the input folder.")
    codes_path = input_dir / "proposed_codes.csv"
    check_codes(codes_path)

    with zipfile.ZipFile(export_path) as archive:
        polygons = cvat.read_polygons(archive.read("annotations.xml").decode())
    frames = {p.name for p in (input_dir / "frames").glob("*.jpg")}
    by_name = {PurePosixPath(name).name: shapes for name, shapes in polygons.items()}
    unknown = sorted(set(by_name) - frames)
    if unknown:
        raise ValueError(f"Polygons for frames not in {input_dir}: {unknown}.")

    detections_path = input_dir / "detections.csv"
    if not detections_path.is_file():
        raise ValueError(f"Missing {detections_path}.")
    frame_numbers = {}
    for name in by_name:
        match = FRAME_PATTERN.fullmatch(name)
        if match is None:
            raise ValueError(f"Cannot read the frame number of {name}.")
        frame_numbers[name] = int(match.group(1))

    shutil.rmtree(video_dir, ignore_errors=True)
    (video_dir / "images").mkdir(parents=True)
    for name in sorted(frames):
        shutil.copyfile(input_dir / "frames" / name, video_dir / "images" / name)
    shutil.copyfile(detections_path, video_dir / "detections.csv")
    shutil.copyfile(codes_path, video_dir / "codes.csv")
    with open(video_dir / "polygons.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(POLYGON_FIELDS)
        for name, shapes in sorted(by_name.items()):
            frame = frame_numbers[name]
            for corners, readable in shapes:
                writer.writerow([frame, *corners.ravel().tolist(), int(readable)])
    print(f"Wrote {len(frames)} frames of {input_dir.name} to {out_dir}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
