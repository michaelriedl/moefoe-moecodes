import pytest

from moecodes.channel import classify, merge


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        (
            "Opening a Pokemon Dream League Booster Box!",
            (False, "excluded:dream league"),
        ),
        (
            "Opening a Pokemon Quick Starter Gift Set Box (1998)",
            (False, "excluded:1998"),
        ),
        ("Opening 2000 Pokemon Cards", (True, "included:pokemon")),
        ("Opening 35 Dragons Exalted Boosters", (True, "included:dragons exalted")),
        ("Opening 60 Lego Minifigure Mystery Blind Bags!", (False, "no_match")),
    ],
)
def test_classify(title, expected):
    assert classify(title, ["dragons exalted", "pokemon"], ["dream league"]) == expected


def video(video_id, title):
    return {
        "video_id": video_id,
        "url": f"u/{video_id}",
        "title": title,
        "duration": "1",
    }


def test_merge_keeps_checked_rows_and_classifies_the_others():
    old = [
        {
            **video("a", "Pokemon"),
            "relevant": "false",
            "reason": "x",
            "checked": "true",
        },
        {
            **video("b", "Pokemon"),
            "relevant": "false",
            "reason": "x",
            "checked": "false",
        },
        {**video("gone", "Lego"), "relevant": "true", "reason": "x", "checked": "true"},
    ]
    videos = [video("a", "Pokemon"), video("b", "Pokemon"), video("new", "Lego")]

    rows = merge(old, videos, ["pokemon"], [])

    assert [
        (r["video_id"], r["relevant"], r["reason"], r["checked"]) for r in rows
    ] == [
        ("a", "false", "x", "true"),
        ("b", "true", "included:pokemon", "false"),
        ("new", "false", "no_match", "false"),
        ("gone", "true", "x", "true"),
    ]
