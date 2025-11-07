import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from ddmd_demonstrator.dataset import Coco128Dataset, DemonstratorDataset
from ddmd_demonstrator.tasks import EvaluationImage


@pytest.fixture
def COCO128() -> Coco128Dataset:
    return Coco128Dataset(
        root_path=Path("test/data/COCO128val/"),
        annotations_path=Path("test/data/COCO128val/instances_val2017.json"),
    )


def test_length(COCO128: Coco128Dataset) -> None:
    assert len(COCO128) == 128


def test_getitem(COCO128: Coco128Dataset) -> None:
    eval_img, results = COCO128[0]
    assert isinstance(eval_img, EvaluationImage)
    assert isinstance(results, list)
    assert all(r.confidence == "groundtruth" for r in results)

    assert eval_img.id == "9"
    assert len(results) == 8


def test_iter(COCO128: Coco128Dataset) -> None:
    for eval_img, results in COCO128:
        assert isinstance(eval_img, EvaluationImage)
        assert isinstance(results, list)
        assert all(r.confidence == "groundtruth" for r in results)


def test_subsets() -> None:
    subsets = {"ss1": ["f1", "f3", "f5", "f6"], "ss2": ["f2", "f3", "f4"]}
    with TemporaryDirectory() as tmpdir:
        fsubset = os.path.join(tmpdir, "subset.toml")
        DemonstratorDataset.dump_subsets(fsubset, subsets)
        assert os.path.exists(fsubset)
        assert DemonstratorDataset.get_subsets() == {}
        loaded_subsets = DemonstratorDataset.get_subsets(fsubset)
    assert loaded_subsets == subsets
