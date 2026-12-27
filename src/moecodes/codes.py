"""Rules for the checked codes of the sightings."""

import re

from moecodes_device.reader import CODE_ALPHABET, CODE_GROUPS, HIDDEN

# The file of the proposed and checked codes in each video folder.
CODES_FILE = "proposed_codes.csv"
KINDS = {"code", "partial", "unreadable", "no_card"}
CHARS = "".join(sorted(CODE_ALPHABET))
# A code has characters of `CODE_ALPHABET` in the dash-separated `CODE_GROUPS`.
CODE_PATTERN = re.compile("-".join(f"[{CHARS}]{{{size}}}" for size in CODE_GROUPS))
# A partial code has the same format, with `HIDDEN` for each hidden character.
PARTIAL_PATTERN = re.compile(
    "-".join(f"[{CHARS}{HIDDEN}]{{{size}}}" for size in CODE_GROUPS)
)


def check_row(kind: str, code: str) -> None:
    """Check the kind and the code of one sighting.

    Raises:
        ValueError: If the kind is wrong, a `code` row has no valid code,
            a `partial` row has no valid code with a `?`, or another row has a code.
    """
    if kind not in KINDS:
        raise ValueError(f"Wrong kind {kind!r}.")
    if kind == "code" and not CODE_PATTERN.fullmatch(code):
        raise ValueError(
            f"Kind code without a valid code: {code!r}. Codes use {CHARS}."
        )
    if kind == "partial" and not (PARTIAL_PATTERN.fullmatch(code) and HIDDEN in code):
        raise ValueError(
            f"Kind partial without a valid code with a {HIDDEN!r}: {code!r}. "
            f"Codes use {CHARS}."
        )
    if kind not in ("code", "partial") and code:
        raise ValueError(f"Kind {kind} with a code.")
