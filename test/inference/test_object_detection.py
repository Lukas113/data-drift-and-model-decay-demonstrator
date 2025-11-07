from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pytest
from more_itertools import one
from sqlmodel import Session, create_engine

from ddmd_demonstrator.augmentations.image import (
    IdentityAugmentation,
)
from ddmd_demonstrator.dataset import Coco128Dataset
from ddmd_demonstrator.inference.object_detection import (
    _run_inference_single_augmentation,
)
from ddmd_demonstrator.persistance import (
    create_db_and_tables,
    get_augmentation,
    get_datasets,
    get_models,
    query_detection_ground_truth,
    query_detection_result,
)
from ddmd_demonstrator.tasks import (
    BoundingBox,
    Category,
    EvaluationImage,
    ModelInfo,
    ObjectDetectionModel,
    ObjectDetectionResult,
)


@pytest.fixture
def coco128() -> Coco128Dataset:
    return Coco128Dataset(
        root_path=Path("test/data/COCO128val/"),
        annotations_path=Path("test/data/COCO128val/instances_val2017.json"),
    )


class DummyModel:
    def get_modelinfo(self) -> ModelInfo:
        return ModelInfo(shortname="DummyModel", longname="DummyModel v1.337")

    def get_categories(self) -> list[Category]:
        return [
            Category(description="foo", code=17),
            Category(description="bar", code=42),
            Category(description="topleft", code=12),
        ]

    def run(
        self, batch: Sequence[EvaluationImage]
    ) -> Sequence[Sequence[ObjectDetectionResult]]:
        return [
            [
                ObjectDetectionResult(
                    confidence=1,
                    label=Category(description="topleft", code=12),
                    bbox=BoundingBox(x=0, y=0, w=1, h=1),
                )
            ]
            for _ in batch
        ]


def test_ground_truths_stored_only_once(coco128: Coco128Dataset):
    engine = create_engine("sqlite:///:memory:")
    create_db_and_tables(engine)

    class YetAnotherIdentityAugmentation(IdentityAugmentation):
        _name = "YetAnotherIdentityAugmentation"

    with Session(engine) as session:
        model = DummyModel()

        _run_inference_single_augmentation(
            session=session,
            dataset=coco128,
            model=cast("ObjectDetectionModel", model),
            augmentation=IdentityAugmentation(None),
        )

        db_dataset = one(get_datasets(session, longname=coco128.longname))
        first_qr = query_detection_ground_truth(session=session, dataset=db_dataset)

        # for images without any annotations a db entry is still generated to mark
        # the non existence of the annotations (hence +1 for each empty image)
        expected_annotation_count = sum(len(gt) if gt else 1 for _, gt in coco128)
        assert len(first_qr) == expected_annotation_count

        # run inference for another augmentation with the same model
        _run_inference_single_augmentation(
            session=session,
            dataset=coco128,
            model=cast("ObjectDetectionModel", model),
            augmentation=YetAnotherIdentityAugmentation(None),
        )
        second_qr = query_detection_ground_truth(session=session, dataset=db_dataset)
        assert len(first_qr) == len(second_qr)


def test_idempotence_of_run_once(coco128: Coco128Dataset):
    engine = create_engine("sqlite:///:memory:")
    create_db_and_tables(engine)

    with Session(engine) as session:
        model = DummyModel()
        augmentation = IdentityAugmentation(None)

        _run_inference_single_augmentation(
            session=session,
            dataset=coco128,
            model=cast("ObjectDetectionModel", model),
            augmentation=augmentation,
        )

        db_dataset = one(get_datasets(session, longname=coco128.longname))
        db_model = one(get_models(session, longname=model.get_modelinfo().longname))
        db_augmentation = get_augmentation(
            session, name=augmentation.get_name(), parameter=None
        )

        first_qr = query_detection_result(
            session=session,
            model=db_model,
            augmentation=db_augmentation,
            dataset=db_dataset,
        )

        assert len(first_qr) == len(coco128)

        # run inference for another augmentation with the same model
        _run_inference_single_augmentation(
            session=session,
            dataset=coco128,
            model=cast("ObjectDetectionModel", model),
            augmentation=augmentation,
        )
        second_qr = query_detection_result(
            session=session,
            dataset=db_dataset,
            model=db_model,
            augmentation=db_augmentation,
        )

        assert len(first_qr) == len(second_qr)
