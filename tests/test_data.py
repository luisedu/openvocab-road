import pytest

from ovroad.data.classes import CLASSES, coco_categories, nuscenes_class
from ovroad.data.contract import check_coco
from ovroad.data.splits import assert_disjoint, assert_test_sealed, group_split


def _imgs(n_groups=10, per=20):
    return [{"id": g * per + i, "dataset": "d", "group": f"g{g}"} for g in range(n_groups) for i in range(per)]


def test_group_split_never_splits_a_group():
    ims = _imgs()
    sp = group_split(ims)
    where = {}
    for name, keys in sp.items():
        for k in keys:
            where[k] = name
    for g in {i["group"] for i in ims}:
        assert len({where[f"d/{i['id']}"] for i in ims if i["group"] == g}) == 1
    assert sum(map(len, sp.values())) == len(ims)


def test_group_split_deterministic():
    assert group_split(_imgs(), seed=1) == group_split(_imgs(), seed=1)


def test_disjoint_and_sealed_gates():
    assert_disjoint(["a"], ["b"])
    with pytest.raises(AssertionError):
        assert_disjoint(["a"], ["a"])
    assert_test_sealed(["t1"], ["a"], ["b"])
    with pytest.raises(AssertionError):
        assert_test_sealed(["t1"], ["a", "t1"])


def test_nuscenes_class_map():
    assert nuscenes_class("human.pedestrian.adult") == "pedestrian"
    assert nuscenes_class("vehicle.bicycle") == "bicycle"
    assert nuscenes_class("vehicle.bus.rigid") == "bus"
    assert nuscenes_class("vehicle.emergency.police") is None
    assert nuscenes_class("movable_object.barrier") is None


def test_contract_catches_bad_boxes():
    coco = {"images": [{"id": 1, "width": 100, "height": 50}], "categories": coco_categories(),
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [90, 0, 20, 10]},
                            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]},
                            {"id": 3, "image_id": 9, "category_id": 1, "bbox": [0, 0, 10, 10]}]}
    errs = check_coco(coco)
    assert any("out of bounds" in e for e in errs) and any("unknown image" in e for e in errs)
    assert len(errs) == 2
    assert [c["name"] for c in coco["categories"]] == list(CLASSES)
