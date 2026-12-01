from moecodes_device.sightings import group_sightings


def test_group_sightings_splits_at_gaps_longer_than_max_gap():
    times = [0.0, 1 / 60, 2 / 60, 0.5, 0.5 + 1 / 60]
    assert group_sightings(times, 0.1) == [0, 0, 0, 1, 1]


def test_group_sightings_keeps_gap_equal_to_max_gap():
    assert group_sightings([0.0, 0.1], 0.1) == [0, 0]
