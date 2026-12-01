"""Grouping of the frames with a code card into sightings."""

from typing import List


def group_sightings(times: List[float], max_gap_seconds: float) -> List[int]:
    """Return the sighting number of each frame with a code card.

    A sighting is one code card in the video. A time difference above
    `max_gap_seconds` between two frames starts a new sighting.

    Args:
        times: Times in seconds of the frames with a code card, in video order.
        max_gap_seconds: Maximum time between two frames of one sighting.
    """
    sightings = []
    sighting = 0
    for i, time in enumerate(times):
        if i and time - times[i - 1] > max_gap_seconds:
            sighting += 1
        sightings.append(sighting)
    return sightings
