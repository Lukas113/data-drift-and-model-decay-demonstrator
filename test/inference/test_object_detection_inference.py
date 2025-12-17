import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

from more_itertools import one
from PIL.Image import Image as PILImage
from sqlalchemy import Engine
from sqlmodel import Session

from ddmd_demonstrator.augmentations.image import (
    IdentityAugmentation,
)
from ddmd_demonstrator.dataset.object_detection import ObjectDetectionDataset
from ddmd_demonstrator.inference.object_detection import (
    _run_inference_single_augmentation,
    _store_dataset_category_information,
    _store_dataset_subset_information,
    _store_general_dataset_information,
    _store_image_augmentation_information,
    _store_model_category_information,
    _store_model_information,
    _store_run_information,
    _store_sample_images,
)
from ddmd_demonstrator.persistence.object_detection import (
    get_augmentation,
    get_augmentations,
    get_dataset_categories,
    get_datasets,
    get_model_categories,
    get_models,
    get_sample_images,
    query_detection_ground_truth,
    query_detection_result,
)
from ddmd_demonstrator.task.object_detection import (
    BoundingBox,
    Category,
    EvaluationImage,
    ModelInfo,
    ObjectDetectionModel,
    ObjectDetectionResult,
)


class YetAnotherIdentityAugmentation(IdentityAugmentation):
    _name = "YetAnotherIdentityAugmentation"


@dataclass
class DummyModel:
    batchsize: int = 10

    def get_modelinfo(self) -> ModelInfo:
        return ModelInfo(shortname="DummyModel", longname="DummyModel v1.337")

    def get_categories(self) -> list[Category]:
        return [
            Category(description="foo", code=17),
            Category(description="bar", code=42),
            Category(description="topleft", code=12),
        ]

    def run_bytes(self, data: bytes) -> Sequence[Sequence[ObjectDetectionResult]]:
        batch = json.loads(data.decode("ascii"))
        print(batch)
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


def test_ground_truths_stored_only_once(
    mem_engine_object_detection: Engine, coco128: ObjectDetectionDataset
):
    with Session(mem_engine_object_detection) as session:
        model = DummyModel()

        _run_inference_single_augmentation(
            session=session,
            dataset=coco128,
            model=cast("ObjectDetectionModel", model),
            augmentation=IdentityAugmentation(None),
            label_mapper_name="mapper-name",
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
            label_mapper_name="mapper-name",
        )
        second_qr = query_detection_ground_truth(session=session, dataset=db_dataset)
        assert len(first_qr) == len(second_qr)


def test_idempotence_of_run_once(
    mem_engine_object_detection: Engine, coco128: ObjectDetectionDataset
):
    with Session(mem_engine_object_detection) as session:
        model = DummyModel()
        augmentation = IdentityAugmentation(None)

        _run_inference_single_augmentation(
            session=session,
            dataset=coco128,
            model=cast("ObjectDetectionModel", model),
            augmentation=augmentation,
            label_mapper_name="mapper-name",
        )

        db_dataset = one(get_datasets(session, longname=coco128.longname))
        db_model = one(get_models(session, longname=model.get_modelinfo().longname))
        db_augmentation = get_augmentation(
            session, name=augmentation.get_name(), parameter=None
        )
        assert db_augmentation is not None
        db_run = _store_run_information(
            session,
            model=db_model,
            dataset=db_dataset,
            augmentation=db_augmentation,
            label_mapper_name="mapper-name",
        )

        first_qr = query_detection_result(session=session, run=db_run)

        assert len(first_qr) == len(coco128)

        # run inference for another augmentation with the same model
        _run_inference_single_augmentation(
            session=session,
            dataset=coco128,
            model=cast("ObjectDetectionModel", model),
            augmentation=augmentation,
            label_mapper_name="mapper-name",
        )
        second_qr = query_detection_result(session=session, run=db_run)

        assert len(first_qr) == len(second_qr)


def test_add_dataset_info(
    mem_engine_object_detection: Engine, coco128: ObjectDetectionDataset
):
    with Session(mem_engine_object_detection) as session:
        assert not get_datasets(session), "new database must be empty"

        db_dataset = _store_general_dataset_information(session, coco128)

        assert db_dataset is not None
        assert db_dataset.id is not None
        assert db_dataset.shortname == coco128.shortname
        assert db_dataset.longname == coco128.longname

        assert get_datasets(session) == [db_dataset]


def test_add_dataset_info_idempotency(
    mem_engine_object_detection: Engine, coco128: ObjectDetectionDataset
):
    with Session(mem_engine_object_detection) as session:
        assert not get_datasets(session), "new database must be empty"

        db_dataset = _store_general_dataset_information(session, coco128)
        assert db_dataset is not None

        assert get_datasets(session) == [db_dataset]

        db_dataset_second = _store_general_dataset_information(session, coco128)
        assert db_dataset == db_dataset_second
        assert get_datasets(session) == [db_dataset], " ".join(
            [
                "Calling `_store_general_dataset_information`",
                "twice resulted in two entries in DB",
            ]
        )


def test_add_dataset_categories(
    mem_engine_object_detection: Engine, coco128: ObjectDetectionDataset
):
    with Session(mem_engine_object_detection) as session:
        db_ds = _store_general_dataset_information(session, coco128)
        assert not get_dataset_categories(session, db_ds), "new database must be empty"

        db_cats = _store_dataset_category_information(session, coco128, db_ds)
        assert db_cats
        assert len(db_cats) == len(coco128.get_categories())

        for cat in coco128.get_categories():
            db_cat = db_cats[cat.code]
            assert db_cat.id is not None
            assert db_cat.code == cat.code
            assert db_cat.name == cat.description


def test_add_dataset_categories_idempotency(
    mem_engine_object_detection: Engine, coco128: ObjectDetectionDataset
):
    with Session(mem_engine_object_detection) as session:
        db_ds = _store_general_dataset_information(session, coco128)
        assert not get_dataset_categories(session, db_ds), "new database must be empty"

        db_cats = _store_dataset_category_information(session, coco128, db_ds)
        assert len(db_cats) == len(coco128.get_categories())
        assert len(get_dataset_categories(session, db_ds)) == len(
            coco128.get_categories()
        )

        db_cats_second = _store_dataset_category_information(session, coco128, db_ds)
        assert len(get_dataset_categories(session, db_ds)) == len(
            coco128.get_categories()
        )
        assert db_cats_second == db_cats


def test_add_model_categories(mem_engine_object_detection: Engine):
    with Session(mem_engine_object_detection) as session:
        model = DummyModel()
        db_model = _store_model_information(session, model.get_modelinfo())
        assert not get_model_categories(session, db_model), "new database must be empty"

        db_cats = _store_model_category_information(
            session, cast("ObjectDetectionModel", model), db_model
        )
        assert db_cats
        assert len(db_cats) == len(model.get_categories())

        for cat in model.get_categories():
            db_cat = db_cats[cat.code]
            assert db_cat.id is not None
            assert db_cat.code == cat.code
            assert db_cat.name == cat.description


def test_add_model_categories_idempotency(mem_engine_object_detection: Engine):
    with Session(mem_engine_object_detection) as session:
        model = DummyModel()
        db_model = _store_model_information(session, model.get_modelinfo())
        assert not get_model_categories(session, db_model), "new database must be empty"

        db_cats = _store_model_category_information(
            session, cast("ObjectDetectionModel", model), db_model
        )
        assert len(db_cats) == len(model.get_categories())
        assert len(get_model_categories(session, db_model)) == len(
            model.get_categories()
        )

        db_cats_second = _store_model_category_information(
            session, cast("ObjectDetectionModel", model), db_model
        )
        assert len(get_model_categories(session, db_model)) == len(
            model.get_categories()
        )
        assert db_cats_second == db_cats


def test_add_model_info(mem_engine_object_detection: Engine):
    with Session(mem_engine_object_detection) as session:
        model = DummyModel()
        assert not get_models(session), "new database must be empty"
        db_model = _store_model_information(session, model.get_modelinfo())
        assert db_model.id is not None
        assert db_model.shortname == model.get_modelinfo().shortname
        assert db_model.longname == model.get_modelinfo().longname
        assert get_models(session) == [db_model]


def test_add_model_info_idempotency(mem_engine_object_detection: Engine):
    with Session(mem_engine_object_detection) as session:
        model = DummyModel()
        assert not get_models(session), "new database must be empty"
        db_model = _store_model_information(session, model.get_modelinfo())
        assert get_models(session) == [db_model]
        db_model_second = _store_model_information(session, model.get_modelinfo())
        assert get_models(session) == [db_model]
        assert db_model == db_model_second


def test_add_augmentation(mem_engine_object_detection: Engine):
    class TestAugmentationWithoutParam(IdentityAugmentation):
        _name = "YetAnotherIdentityAugmentation"
        _parameter_name = "strength"

    class TestAugmentationWithParam(IdentityAugmentation):
        _name = "IdentityWithParam"
        _parameterized = True
        _parameter_name = "some param"

    with Session(mem_engine_object_detection) as session:
        augmentation_without_param = TestAugmentationWithoutParam(None)
        augmentation_with_param = TestAugmentationWithParam(3.14)
        assert not get_augmentations(session), "new database must be empty"

        db_aug = _store_image_augmentation_information(
            session, augmentation_without_param
        )
        assert db_aug.id is not None
        assert db_aug.name == TestAugmentationWithoutParam._name
        assert db_aug.parameter_name == TestAugmentationWithoutParam._parameter_name
        assert db_aug.parameter is None

        assert get_augmentations(session) == [db_aug]

        db_aug_with = _store_image_augmentation_information(
            session, augmentation_with_param
        )
        assert db_aug_with.id is not None
        assert db_aug_with.name == TestAugmentationWithParam._name
        assert db_aug_with.parameter_name == TestAugmentationWithParam._parameter_name
        assert db_aug_with.parameter == 3.14

        assert len(get_augmentations(session)) == 2


def test_add_augmentation_idempotency(mem_engine_object_detection: Engine):
    class TestAugmentationWithoutParam(IdentityAugmentation):
        _name = "YetAnotherIdentityAugmentation"

    with Session(mem_engine_object_detection) as session:
        augmentation_without_param = TestAugmentationWithoutParam(None)
        assert not get_augmentations(session), "new database must be empty"

        db_aug = _store_image_augmentation_information(
            session, augmentation_without_param
        )
        assert get_augmentations(session) == [db_aug]
        db_aug = _store_image_augmentation_information(
            session, augmentation_without_param
        )
        assert get_augmentations(session) == [db_aug]


def test_store_sample_images(
    mem_engine_object_detection: Engine, coco128: ObjectDetectionDataset
):
    sample_img_cnt = 13
    assert sample_img_cnt < len(coco128)

    with Session(mem_engine_object_detection) as session:
        db_ds = _store_general_dataset_information(session, coco128)
        assert not get_sample_images(session), "new database must be empty"
        _store_sample_images(
            session,
            db_dataset=db_ds,
            dataset=coco128,
            sample_image_count=sample_img_cnt,
        )

        samples = get_sample_images(session)
        assert len(samples) == sample_img_cnt

        dataset_image_ids = {img.id for img, _ in coco128}
        assert len({s.image_id for s in samples}) == len(samples), (
            "sample `image_id`s must be unique but contain duplicates"
        )

        for s in samples:
            assert s.id is not None
            assert s.image_id in dataset_image_ids
            assert s.dataset_id == db_ds.id
            assert isinstance(s.decode(), PILImage)


def test_store_sample_images_idempotency(
    mem_engine_object_detection: Engine, coco128: ObjectDetectionDataset
):
    sample_img_cnt = 13
    assert sample_img_cnt < len(coco128)

    with Session(mem_engine_object_detection) as session:
        db_ds = _store_general_dataset_information(session, coco128)
        assert not get_sample_images(session), "new database must be empty"

        _store_sample_images(
            session,
            db_dataset=db_ds,
            dataset=coco128,
            sample_image_count=sample_img_cnt,
        )

        first_sample_ids = [s.image_id for s in get_sample_images(session, db_ds)]
        assert len(first_sample_ids) == sample_img_cnt

        _store_sample_images(
            session,
            db_dataset=db_ds,
            dataset=coco128,
            sample_image_count=sample_img_cnt,
        )
        second_sample_ids = [s.image_id for s in get_sample_images(session, db_ds)]
        assert first_sample_ids == second_sample_ids

        assert len(set(second_sample_ids)) == len(second_sample_ids), (
            "sample `image_id`s must be unique but contain duplicates"
        )


def test_store_subset_information(
    mem_engine_object_detection: Engine, coco128: ObjectDetectionDataset
) -> None:
    # make sure the test dataset contains non empty subsets
    assert coco128.get_subsets()
    for subset in coco128.get_subsets():
        assert subset.ids

    with Session(mem_engine_object_detection) as session:
        db_ds = _store_general_dataset_information(session, coco128)
        assert not db_ds.subsets, "no subsets should exist in the database yet"
        _store_dataset_subset_information(session, db_dataset=db_ds, dataset=coco128)
        assert len(db_ds.subsets) == len(coco128.get_subsets())

        subsets_by_name = {s.name: s.ids for s in coco128.get_subsets()}
        for s in db_ds.subsets:
            assert s.name in subsets_by_name
            assert sorted(img.image_id for img in s.images) == sorted(
                subsets_by_name[s.name]
            )


def test_store_subset_information_idempotency(
    mem_engine_object_detection: Engine, coco128: ObjectDetectionDataset
) -> None:
    # make sure the test dataset contains non empty subsets
    assert coco128.get_subsets()
    for subset in coco128.get_subsets():
        assert subset.ids

    with Session(mem_engine_object_detection) as session:
        db_ds = _store_general_dataset_information(session, coco128)
        assert not db_ds.subsets, "no subsets should exist in the database yet"
        _store_dataset_subset_information(session, db_dataset=db_ds, dataset=coco128)
        assert len(db_ds.subsets) == len(coco128.get_subsets())

        _store_dataset_subset_information(session, db_dataset=db_ds, dataset=coco128)
        assert len(db_ds.subsets) == len(coco128.get_subsets())


def test_run_inference_single_stores_subsets(
    mem_engine_object_detection: Engine, coco128: ObjectDetectionDataset
) -> None:
    with Session(mem_engine_object_detection) as session:
        assert not get_datasets(session), "new database must be empty"
        augmentation = IdentityAugmentation(None)
        model = DummyModel()
        _run_inference_single_augmentation(
            session,
            dataset=coco128,
            augmentation=augmentation,
            model=cast("ObjectDetectionModel", model),
            label_mapper_name="mapper-name",
        )

        assert len(one(get_datasets(session)).subsets) == len(coco128.get_subsets())
