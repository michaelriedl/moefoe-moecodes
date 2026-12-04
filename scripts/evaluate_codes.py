"""Compare the codes that the code reader outputs with the checked codes.

Only the validation sightings of the video count, because the models trained on
the other sightings. Use the `val_fraction` of the training run.

Usage:
    uv run --extra cpu python scripts/evaluate_codes.py <output_video_dir> \
        data/code-dataset/frames <val_fraction>
"""

import csv
import statistics
import sys
from pathlib import Path

from moecodes.code_dataset import load_codes, val_sightings

# A code has 13 characters without the dashes.
CODE_LENGTH = 13


def _mean(values: list[float]) -> float:
    """Return the mean of the values, or 0 when there are none."""
    return statistics.fmean(values) if values else 0.0


def evaluate(
    output_rows: list[dict[str, str]],
    output_codes: list[dict[str, str]],
    checked_rows: list[dict[str, str]],
    checked_codes: list[dict[str, str]],
    val_sightings: set[int],
) -> dict[str, float]:
    """Compare the output codes with the checked codes of one video.

    Match each checked validation sighting to the output sighting with the most
    shared frames. A sighting without a shared frame is unmatched. An unmatched
    sighting has a confidence of 0, and its code counts as wrong.

    Args:
        output_rows: Rows of the output `detections.csv` with `sighting` and `frame`.
        output_codes: Rows of the output `codes.csv`.
        checked_rows: Rows of the dataset `detections.csv` with `sighting` and `frame`.
        checked_codes: Rows of the checked `codes.csv` of this video.
        val_sightings: Checked sighting numbers for validation.

    Returns:
        The share of exact codes and of correct characters over the `code`
        sightings, and the number of `unreadable` and `no_card` sightings. For
        each of the four groups, the mean confidence. A mean over no sightings is 0.
    """

    def frames(rows: list[dict[str, str]]) -> dict[str, set[str]]:
        result: dict[str, set[str]] = {}
        for row in rows:
            result.setdefault(row["sighting"], set()).add(row["frame"])
        return result

    output_frames = frames(output_rows)
    checked_frames = frames(checked_rows)
    output_by_sighting = {row["sighting"]: row for row in output_codes}

    def match(sighting: str) -> dict[str, str] | None:
        shared = {
            other: len(checked_frames.get(sighting, set()) & found)
            for other, found in output_frames.items()
        }
        best = max(shared, key=lambda other: shared[other], default=None)
        if best is None or shared[best] == 0:
            return None
        return output_by_sighting.get(best)

    exact: list[bool] = []
    chars: list[int] = []
    confidences: dict[str, list[float]] = {
        "correct": [],
        "wrong": [],
        "unreadable": [],
        "no_card": [],
    }
    for checked in checked_codes:
        if int(checked["sighting"]) not in val_sightings:
            continue
        found = match(checked["sighting"])
        confidence = float(found["confidence"]) if found else 0.0
        if checked["kind"] != "code":
            confidences[checked["kind"]].append(confidence)
            continue
        want = checked["code"].replace("-", "")
        got = (found["code"] if found else "").replace("-", "")
        correct = sum(a == b for a, b in zip(want, got, strict=False))
        exact.append(want == got)
        chars.append(correct)
        confidences["correct" if want == got else "wrong"].append(confidence)

    return {
        "exact_share": _mean([float(e) for e in exact]),
        "char_share": sum(chars) / (CODE_LENGTH * len(chars)) if chars else 0.0,
        "unreadable": len(confidences["unreadable"]),
        "no_card": len(confidences["no_card"]),
        **{f"{name}_confidence": _mean(values) for name, values in confidences.items()},
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open() as file:
        return list(csv.DictReader(file))


def main(output_dir: Path, dataset_dir: Path, val_fraction: float) -> None:
    """Print the metrics of the code reader for one video.

    Args:
        output_dir: Output folder of one video, named like the video id.
        dataset_dir: Folder with one `<video_id>` folder for each video.
        val_fraction: Share of the sightings of each video for validation.
    """
    video_id = output_dir.name
    val = val_sightings(load_codes(dataset_dir), val_fraction)[0]
    result = evaluate(
        _read_csv(output_dir / "detections.csv"),
        _read_csv(output_dir / "codes.csv"),
        _read_csv(dataset_dir / video_id / "detections.csv"),
        _read_csv(dataset_dir / video_id / "codes.csv"),
        {sighting for video, sighting in val if video == video_id},
    )
    for name, value in result.items():
        print(f"{video_id}: {name} {value:.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]))
