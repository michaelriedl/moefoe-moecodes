"""Propose the code of each sighting from the output of the read stage.

Run `scripts/read_onnx.py` on the video folder first. The script turns
`codes.csv` into `proposed_codes.csv`. Check and correct the proposals by hand.
A sighting without a code gets `kind=unreadable`, and a code with `?` gets
`kind=partial`.

Usage:
    uv run python scripts/propose_codes.py data/codes/<video_id>
"""

import csv
import sys
from pathlib import Path

from moecodes_device.reader import HIDDEN

from moecodes.codes import CODES_FILE

FIELDS = ["video_id", "sighting", "kind", "code", "proposal", "proposal_score"]


def kind(code: str) -> str:
    """Give the kind of a read code: `code`, `partial` or `unreadable`."""
    if not code:
        return "unreadable"
    return "partial" if HIDDEN in code else "code"


def propose(codes: list[dict[str, str]]) -> list[dict[str, str]]:
    """Make one proposed row from each row of `codes.csv`."""
    return [
        {
            "video_id": row["video_id"],
            "sighting": row["sighting"],
            "kind": kind(row["code"]),
            "code": row["code"],
            "proposal": row["code"],
            "proposal_score": row["confidence"],
        }
        for row in codes
    ]


def main(video_dir: Path) -> None:
    """Write `proposed_codes.csv` for one video folder.

    Raises:
        FileExistsError: If `proposed_codes.csv` exists. It can have checked codes.
    """
    path = video_dir / CODES_FILE
    if path.exists():
        raise FileExistsError(f"{path} exists. Remove it to propose again.")
    with open(video_dir / "codes.csv", newline="") as f:
        rows = propose(list(csv.DictReader(f)))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
