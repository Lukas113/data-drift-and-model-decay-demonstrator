"""Main evaluation script."""

from ddmd_demonstrator.augmentations.image import GrayscaleAugmentation

from math import ceil

from more_itertools import one
from tqdm import tqdm

from pathlib import Path
from ddmd_demonstrator.dataset import (
    Coco128Dataset,
    DemonstratorDataset,
    ObjectDetectionDataset,
    batch,
)
from ddmd_demonstrator.persistance import (
    get_datasets,
    query_detection_ground_truth,
    Dataset as DBDataset,
    create_db_and_tables,
    get_models,
    get_dataset_categories,
    get_model_categories,
    Model as DBModel,
    ObjectDetectionEvalResult as DBDetectionResult,
    ObjectDetectionGroundTruth as DBDetectionGroundTruth,
    get_augmentation,
    ImageAugmentation as DBImageAugmentation,
    ModelCategory as DBModelCategory,
    DatasetCategory as DBDatasetCategory,
    query_detection_result,
)
from ddmd_demonstrator.augmentations.image import (
    ImageAugmentation,
)
from sqlmodel import Session, create_engine

from ddmd_demonstrator.tasks import (
    ObjectDetectionModel,
    ModelInfo,
    ObjectDetectionResult,
)

from collections.abc import Sequence


def _store_general_dataset_information[T_in, T_out](
    session: Session, dataset: DemonstratorDataset[T_in, T_out]
) -> DBDataset:
    if existing_datasets := get_datasets(session, longname=dataset.longname):
        assert all(ds.shortname == dataset.shortname for ds in existing_datasets), (
            "Dataset with same longname but different shortname already exists"
        )
        db_ds = existing_datasets[0]

    else:
        db_ds = DBDataset(shortname=dataset.shortname, longname=dataset.longname)
        session.add(db_ds)
        session.commit()
        session.refresh(db_ds)

    return db_ds


def _store_image_augmentation_information(
    session: Session, augmentation: ImageAugmentation
) -> DBImageAugmentation:
    if existing_augmentation := get_augmentation(session, augmentation.get_name()):
        return existing_augmentation

    else:
        db_aug = DBImageAugmentation(
            name=augmentation.get_name(), strength=augmentation.parameter
        )
        session.add(db_aug)
        session.commit()
        session.refresh(db_aug)
        return db_aug


def _store_model_information(session: Session, model_info: ModelInfo) -> DBModel:
    if existing_models := get_models(session, longname=model_info.longname):
        assert all(mdl.shortname == model_info.shortname for mdl in existing_models), (
            "Model with same longname but different shortname already exists"
        )
        db_mdl = existing_models[0]

    else:
        db_mdl = DBModel(shortname=model_info.shortname, longname=model_info.longname)
        session.add(db_mdl)
        session.commit()
        session.refresh(db_mdl)

    return db_mdl


def _store_dataset_category_information(
    session: Session, dataset: ObjectDetectionDataset, db_dataset: DBDataset
) -> dict[int, DBDatasetCategory]:
    assert db_dataset.id is not None

    existing_categories = get_dataset_categories(session, dataset=db_dataset)
    for cat in dataset.get_categories():
        db_cat = DBDatasetCategory(
            dataset_id=db_dataset.id, name=cat.description, code=cat.code
        )
        if db_cat not in existing_categories:
            session.add(db_cat)

    session.commit()
    return {
        cat.code: cat for cat in get_dataset_categories(session, dataset=db_dataset)
    }


def _store_model_category_information(
    session: Session, model: ObjectDetectionModel, db_model: DBModel
) -> dict[int, DBModelCategory]:
    assert db_model.id is not None

    existing_categories = get_model_categories(session, model=db_model)
    for cat in model.get_categories():
        db_cat = DBModelCategory(
            model_id=db_model.id, name=cat.description, code=cat.code
        )
        if db_cat not in existing_categories:
            session.add(db_cat)

    session.commit()
    return {cat.code: cat for cat in get_model_categories(session, model=db_model)}


def _store_object_detection_results(
    session: Session,
    results: Sequence[ObjectDetectionResult],
    *,
    image_id: str,
    model: DBModel,
    dataset: DBDataset,
    augmentation: DBImageAugmentation,
    db_categories: dict[int, DBModelCategory],
) -> None:
    assert dataset.id is not None
    assert model.id is not None
    assert augmentation.id is not None

    if results:
        for i, res in enumerate(results):
            cat_id = db_categories[res.label.code].id
            assert cat_id is not None
            db_res = DBDetectionResult(
                image_id=image_id,
                model_id=model.id,
                dataset_id=dataset.id,
                augmentation_id=augmentation.id,
                index=i,
                label=cat_id,
                bbox_x=res.bbox.x,
                bbox_y=res.bbox.y,
                bbox_w=res.bbox.w,
                bbox_h=res.bbox.h,
            )
            session.add(db_res)
        session.commit()

    else:
        # no bounding boxes
        db_res = DBDetectionResult(
            image_id=image_id,
            model_id=model.id,
            dataset_id=dataset.id,
            augmentation_id=augmentation.id,
            index=None,
            label=None,
            bbox_x=None,
            bbox_y=None,
            bbox_h=None,
            bbox_w=None,
        )
        session.add(db_res)
        session.commit()


def _store_object_detection_ground_truth(
    session: Session,
    truths: Sequence[ObjectDetectionResult],
    *,
    image_id: str,
    dataset: DBDataset,
    db_categories: dict[int, DBDatasetCategory],
) -> None:
    assert dataset.id is not None

    if truths:
        for i, res in enumerate(truths):
            cat_id = db_categories[res.label.code].id
            assert cat_id is not None
            db_res = DBDetectionGroundTruth(
                image_id=image_id,
                dataset_id=dataset.id,
                index=i,
                label=cat_id,
                bbox_x=res.bbox.x,
                bbox_y=res.bbox.y,
                bbox_w=res.bbox.w,
                bbox_h=res.bbox.h,
            )
            session.add(db_res)
        session.commit()

    else:
        # no bounding boxes
        db_res = DBDetectionGroundTruth(
            image_id=image_id,
            dataset_id=dataset.id,
            index=None,
            label=None,
            bbox_x=None,
            bbox_y=None,
            bbox_h=None,
            bbox_w=None,
        )
        session.add(db_res)
        session.commit()


def evaluate_object_detection(
    session: Session,
    dataset: ObjectDetectionDataset,
    augmentation: ImageAugmentation,
    model: ObjectDetectionModel,
) -> None:
    """Evaluate the model on the dataset."""
    db_ds = _store_general_dataset_information(session, dataset)
    db_augment = _store_image_augmentation_information(session, augmentation)
    db_model = _store_model_information(session, model.get_modelinfo())
    db_dataset_categories = _store_dataset_category_information(session, dataset, db_ds)
    db_model_categories = _store_model_category_information(session, model, db_model)

    assert db_ds.id is not None
    assert db_model.id is not None

    inferred_image_ids: set[str] = {
        res.image_id
        for res in query_detection_result(
            session,
            model=db_model,
            dataset=db_ds,
            augmentation=db_augment,
        )
    }

    # run batchwise inference
    bs = 10
    for image_batch, model_targets in tqdm(
        batch(
            dataset,
            batchsize=bs,
            input_filter=lambda image: image.id not in inferred_image_ids,
        ),
        total=ceil(len(dataset) / bs),
    ):
        assert image_batch, "no images in batch"
        preds = model.run([augmentation(img) for img in image_batch])

        # iterate over batch
        for image, predictions, ground_truths in zip(
            image_batch, preds, model_targets, strict=True
        ):
            # add ground truth
            _store_object_detection_ground_truth(
                session,
                ground_truths,
                image_id=image.id,
                dataset=db_ds,
                db_categories=db_dataset_categories,
            )

            # add model results
            _store_object_detection_results(
                session,
                predictions,
                image_id=image.id,
                model=db_model,
                dataset=db_ds,
                augmentation=db_augment,
                db_categories=db_model_categories,
            )


def main() -> None:
    """Main method."""
    model = ObjectDetectionModel(url="http://localhost:5000/yolo11s")
    dataset = Coco128Dataset(
        root=Path("data/COCO128/val2017/"),
        annotations_path=Path("data/COCO128/annotations/instances_val2017.json"),
    )
    augmentation = GrayscaleAugmentation()
    engine = create_engine("sqlite:///test.db")
    create_db_and_tables(engine)
    with Session(engine) as session:
        evaluate_object_detection(
            session,
            dataset,
            augmentation,
            model,
        )

        # query db to check results
        db_model = one(get_models(session, longname=model.get_modelinfo().longname))
        db_dataset = one(get_datasets(session, longname=dataset.longname))
        db_augmentation = get_augmentation(session, name=augmentation.get_name())
        assert db_augmentation is not None

        results = query_detection_result(
            session,
            model=db_model,
            dataset=db_dataset,
            augmentation=db_augmentation,
        )

        print(f"{len(results)=}")

        truths = query_detection_ground_truth(
            session,
            dataset=db_dataset,
        )

        print(f"{len(truths)=}")


if __name__ == "__main__":
    main()
