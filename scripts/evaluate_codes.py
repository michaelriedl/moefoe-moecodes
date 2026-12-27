"""Compare the codes that the code reader outputs with the checked codes.

The checked folder is a detector output folder with a checked
`proposed_codes.csv`, from `scripts/review_codes.py`.

Usage:
    uv run python scripts/evaluate_codes.py <output_video_dir> data/codes/<id>
"""

import csv
import statistics
import sys
from pathlib import Path

from moecodes_device.reader import CODE_LENGTH, HIDDEN

from moecodes.codes import CODES_FILE


def _mean(values: list[float]) -> float:
    """Return the mean of the values, or 0 when there are none."""
    return statistics.fmean(values) if values else 0.0


def evaluate(
    output_rows: list[dict[str, str]],
    output_codes: list[dict[str, str]],
    checked_rows: list[dict[str, str]],
    checked_codes: list[dict[str, str]],
) -> dict[str, float]:
    """Compare the output codes with the checked codes of one video.

    Match each checked sighting to the output sighting with the most
    shared frames. A sighting without a shared frame is unmatched. An unmatched
    sighting has a confidence of 0, and its code counts as wrong.

    Args:
        output_rows: Rows of the output `detections.csv` with `sighting` and `frame`.
        output_codes: Rows of the output `codes.csv`.
        checked_rows: Rows of the dataset `detections.csv` with `sighting` and `frame`.
        checked_codes: Rows of the checked `proposed_codes.csv` of this video.

    Returns:
        The share of exact codes and of correct characters over the `code`
        sightings, the number of `unreadable`, `no_card` and `partial` sightings,
        the number of `partial` sightings with an output code that agrees with
        the visible characters, and the number of false codes. A false code is
        an output code on an `unreadable` or `no_card` sighting, or one that
        disagrees with a `partial` code. For each group, the mean confidence.
        A mean over no sightings is 0.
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
        "partial": [],
        "unreadable": [],
        "no_card": [],
    }
    false_codes = 0
    partial_matches = 0
    for checked in checked_codes:
        found = match(checked["sighting"])
        confidence = float(found["confidence"]) if found else 0.0
        if checked["kind"] == "partial":
            confidences["partial"].append(confidence)
            if found and found["code"]:
                # A read code that agrees with all visible characters is a match.
                # A hidden character in the read code agrees with any character.
                agrees = all(
                    HIDDEN in (a, b) or a == b
                    for a, b in zip(checked["code"], found["code"], strict=True)
                )
                partial_matches += agrees
                false_codes += not agrees
            continue
        if checked["kind"] != "code":
            confidences[checked["kind"]].append(confidence)
            false_codes += bool(found and found["code"])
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
        "partial": len(confidences["partial"]),
        "partial_matches": partial_matches,
        "false_codes": false_codes,
        **{f"{name}_confidence": _mean(values) for name, values in confidences.items()},
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open() as file:
        return list(csv.DictReader(file))


def main(output_dir: Path, checked_dir: Path) -> None:
    """Print the metrics of the code reader for one video.

    Args:
        output_dir: Output folder of the read stage for one video.
        checked_dir: Detector output folder of the same video with the checked codes.
    """
    result = evaluate(
        _read_csv(output_dir / "detections.csv"),
        _read_csv(output_dir / "codes.csv"),
        _read_csv(checked_dir / "detections.csv"),
        _read_csv(checked_dir / CODES_FILE),
    )
    for name, value in result.items():
        print(f"{output_dir.name}: {name} {value:.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
