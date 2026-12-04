"""Rules for the checked codes of the sightings."""

import re

KINDS = {"code", "unreadable", "no_card"}
# A code has 13 letters and digits, in the groups 3-4-3-3.
CODE_PATTERN = re.compile(r"[A-Z0-9]{3}-[A-Z0-9]{4}-[A-Z0-9]{3}-[A-Z0-9]{3}")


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
