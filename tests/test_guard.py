import pytest

from ovroad.data.guard import DataPolicyError, check_path


@pytest.fixture
def roots(tmp_path):
    kitti = tmp_path / "kitti/image_2_root"
    nus = tmp_path / "nuscenes/samples"
    other = tmp_path / "private_set"
    for d in (kitti, nus, other):
        d.mkdir(parents=True)
    return {"kitti": kitti, "nus": nus, "other": other, "allowed": (kitti, nus)}


def test_allowed(roots):
    assert check_path(roots["kitti"] / "training/image_2/000001.png", roots["allowed"], [])
    assert check_path(roots["nus"] / "CAM_FRONT/a.jpg", roots["allowed"], [])


def test_outside_allowlist_blocked(roots, tmp_path):
    for p in (roots["other"] / "a.png", tmp_path / "kitti/other_folder/a.png", "/etc/passwd"):
        with pytest.raises(DataPolicyError):
            check_path(p, roots["allowed"], [])


def test_blocked_word_below_root_blocked_case_insensitive(roots):
    with pytest.raises(DataPolicyError):
        check_path(roots["kitti"] / "training/image_2_Secret/a.png", roots["allowed"], ["secret"])


def test_blocked_word_in_root_prefix_is_exempt(tmp_path):
    root = tmp_path / "secret_home/data"
    root.mkdir(parents=True)
    assert check_path(root / "a.png", (root,), ["secret"])


def test_dotdot_escape_blocked(roots):
    with pytest.raises(DataPolicyError):
        check_path(roots["kitti"] / "../../private_set/a.png", roots["allowed"], [])
