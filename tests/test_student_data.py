from ovroad.student.dataset import _line, nested_fractions


def test_nested_fractions_are_nested_and_sized():
    keys = [f"kitti/{i}" for i in range(100)]
    f = nested_fractions(keys, [0.1, 0.25, 1.0], seed=0)
    assert len(f[0.1]) == 10 and len(f[0.25]) == 25 and len(f[1.0]) == 100
    assert set(f[0.1]) <= set(f[0.25]) <= set(f[1.0])
    assert f == nested_fractions(keys, [0.1, 0.25, 1.0], seed=0)


def test_yolo_line_normalised_center_and_degenerate_dropped():
    assert _line(3, [10, 20, 40, 20], 100, 100) == "3 0.300000 0.300000 0.400000 0.200000"
    assert _line(0, [10, 20, 0.5, 20], 100, 100) is None
