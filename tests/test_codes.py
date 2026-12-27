import pytest

from moecodes.codes import check_row


def test_check_row_accepts_valid_rows():
    check_row("code", "J4J-RNBW-KZ7-MT9")
    check_row("no_card", "")
    check_row("partial", "J4J-RNBW-KZ7-MT?")


@pytest.mark.parametrize(
    ("kind", "code"),
    [
        ("maybe", ""),
        ("code", "J4JRNBW"),
        ("code", "J4J-RNBW-KZ7-MTO"),  # O is not a code character.
        ("unreadable", "J4J-RNBW-KZ7-MT9"),
        ("code", "J4J-RNBW-KZ7-MT?"),
        ("partial", "J4J-RNBW-KZ7-MT9"),
    ],
)
def test_check_row_refuses_wrong_rows(kind, code):
    with pytest.raises(ValueError):
        check_row(kind, code)
