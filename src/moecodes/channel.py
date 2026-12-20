"""List the videos of a YouTube channel and mark the relevant card openings."""

import csv
import re

import hydra
from omegaconf import DictConfig, OmegaConf
from yt_dlp import YoutubeDL

from moecodes.config import ChannelConfig

FIELDS = ["video_id", "url", "title", "duration", "relevant", "reason", "checked"]
VINTAGE_YEAR = re.compile(r"\((199[6-9]|200\d)\)")


def classify(title: str, include: list[str], exclude: list[str]) -> tuple[bool, str]:
    """Decide if a video title is relevant.

    An exclude term or a year from 1996 to 2009 in parentheses wins over an
    include term.

    Returns:
        The decision and its reason, for example `included:<term>`.
    """
    lower = title.lower()
    for term in exclude:
        if term in lower:
            return False, f"excluded:{term}"
    year = VINTAGE_YEAR.search(lower)
    if year:
        return False, f"excluded:{year.group(1)}"
    for term in include:
        if term in lower:
            return True, f"included:{term}"
    return False, "no_match"


def merge(
    old: list[dict[str, str]],
    videos: list[dict[str, str]],
    include: list[str],
    exclude: list[str],
) -> list[dict[str, str]]:
    """Classify the listed videos again and keep the rows that a person checked.

    Args:
        old: Rows of the earlier CSV file.
        videos: Listed videos with `video_id`, `url`, `title` and `duration`.
        include: Terms that make a title relevant.
        exclude: Terms that make a title not relevant.

    Returns:
        The rows in the order of `videos`, then the checked rows of videos that
        are not listed now.
    """
    checked = {row["video_id"]: row for row in old if row["checked"].lower() == "true"}
    rows = []
    for video in videos:
        if video["video_id"] in checked:
            rows.append(checked.pop(video["video_id"]))
            continue
        relevant, reason = classify(video["title"], include, exclude)
        rows.append(
            {
                **video,
                "relevant": str(relevant).lower(),
                "reason": reason,
                "checked": "false",
            }
        )
    return rows + list(checked.values())


def list_videos(channel_url: str) -> list[dict[str, str]]:
    """List the videos of a channel without the Shorts and the live streams."""
    with YoutubeDL({"extract_flat": True, "quiet": True}) as ydl:
        info = ydl.extract_info(f"{channel_url.rstrip('/')}/videos", download=False)
    return [
        {
            "video_id": entry["id"],
            "url": f"https://youtu.be/{entry['id']}",
            "title": entry.get("title") or "",
            "duration": ""
            if entry.get("duration") is None
            else str(int(entry["duration"])),
        }
        for entry in info["entries"]
    ]


@hydra.main(version_base=None, config_path="configs", config_name="channel")
def main(cfg: DictConfig) -> None:
    """Write the video list of the channel to a CSV file."""
    config = ChannelConfig.model_validate(OmegaConf.to_container(cfg, resolve=True))
    old = []
    if config.output.exists():
        with open(config.output, newline="") as f:
            old = list(csv.DictReader(f))
    include = [term.lower() for term in config.include]
    exclude = [term.lower() for term in config.exclude]
    rows = merge(old, list_videos(str(config.channel_url)), include, exclude)
    config.output.parent.mkdir(parents=True, exist_ok=True)
    with open(config.output, "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
