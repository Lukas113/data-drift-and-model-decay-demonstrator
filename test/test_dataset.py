from pathlib import Path

import pytest

from ddmd_demonstrator.dataset import Coco128Dataset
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
