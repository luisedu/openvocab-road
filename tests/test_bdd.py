from ovroad.data.bdd100k import merge_riders


def test_rider_merges_with_overlapping_bike_into_union():
    cyc, un, used = merge_riders([[10, 10, 20, 40]], [[8, 30, 30, 20], [200, 200, 10, 10]])
    assert cyc == [[8, 10, 30, 40]] and un == [] and used == {0}


def test_rider_without_bike_is_unmatched_and_bike_used_once():
    cyc, un, used = merge_riders([[10, 10, 20, 40], [12, 12, 20, 40]], [[8, 30, 30, 20]])
    assert len(cyc) == 1 and len(un) == 1 and used == {0}
    cyc, un, _ = merge_riders([[0, 0, 10, 10]], [])
    assert cyc == [] and un == [[0, 0, 10, 10]]
