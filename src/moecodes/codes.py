"""Rules for the checked codes of the sightings."""

import re

from moecodes_device.reader import CODE_GROUPS

KINDS = {"code", "unreadable", "no_card"}
# A code has upper-case letters and digits in the dash-separated `CODE_GROUPS`.
CODE_PATTERN = re.compile("-".join(f"[A-Z0-9]{{{size}}}" for size in CODE_GROUPS))


def check_row(kind: str, code: str) -> None:
    """Check the kind and the code of one sighting.

    Raises:
        ValueError: If the kind is wrong, a `code` row has no valid code,
            or another row has a code.
    """
    if kind not in KINDS:
        raise ValueError(f"Wrong kind {kind!r}.")
    if kind == "code" and not CODE_PATTERN.fullmatch(code):
        raise ValueError(f"Kind code without a valid code: {code!r}.")
    if kind != "code" and code:
        raise ValueError(f"Kind {kind} with a code.")
