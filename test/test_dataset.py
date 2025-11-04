from ddmd_demonstrator.tasks import EvaluationImage
import pytest
from pathlib import Path
from ddmd_demonstrator.dataset import Coco128Dataset


@pytest.fixture
def COCO128() -> Coco128Dataset:
    return Coco128Dataset(
        root=Path("data/COCO128/val2017/"),
        annotations_path=Path("data/COCO128/annotations/instances_val2017.json"),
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
