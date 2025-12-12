import os
from tempfile import TemporaryDirectory
from typing import cast

from ddmd_demonstrator.dataset.object_detection import (
    Coco128Dataset,
    DemonstratorDataset,
    ObjectID,
    Subset,
)
from ddmd_demonstrator.task.object_detection import EvaluationImage


def test_length(coco128: Coco128Dataset) -> None:
    assert len(coco128) == 128


def test_getitem(coco128: Coco128Dataset) -> None:
    eval_img, results = coco128[0]
    assert isinstance(eval_img, EvaluationImage)
    assert isinstance(results, list)
    assert all(r.confidence == "groundtruth" for r in results)

    assert eval_img.id == "9"
    assert len(results) == 8


def test_iter(coco128: Coco128Dataset) -> None:
    for eval_img, results in coco128:
        assert isinstance(eval_img, EvaluationImage)
        assert isinstance(results, list)
        assert all(r.confidence == "groundtruth" for r in results)


def test_subsets() -> None:
    subsets = [
        Subset("ss1", cast("list[ObjectID]", ["f1", "f3", "f5", "f6"])),
        Subset("ss2", cast("list[ObjectID]", ["f2", "f3", "f4"])),
    ]

    with TemporaryDirectory() as tmpdir:
        fsubset = os.path.join(tmpdir, "subset.toml")
        DemonstratorDataset.dump_subsets(fsubset, subsets)

        assert os.path.exists(fsubset)

        loaded_subsets = DemonstratorDataset.load_subsets(fsubset)
        assert loaded_subsets == subsets


def test_load_empty_subset_file() -> None:
    assert DemonstratorDataset.load_subsets() == []
