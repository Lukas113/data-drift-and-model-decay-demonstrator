"""Main evaluation script."""

import json
from collections.abc import Sequence
from itertools import product
from math import ceil
from multiprocessing import Pool
from typing import Any

import numpy as np
from pydantic.json import pydantic_encoder
from sqlmodel import Session, create_engine
from tqdm import tqdm

from ddmd_demonstrator.augmentations.image import (
    ImageAugmentation,
    augmentations as image_augmentations,
)
from ddmd_demonstrator.config.object_detection import ObjectDetectionConfig
from ddmd_demonstrator.dataset.object_detection import (
    DemonstratorDataset,
    ObjectDetectionDataset,
    batch,
    datasets,
)
from ddmd_demonstrator.evaluation.object_detection import Evaluator
from ddmd_demonstrator.label_mapping import get_mapper_name
from ddmd_demonstrator.persistence.object_detection import (
    Dataset as DBDataset,
    DatasetCategory as DBDatasetCategory,
    ImageAugmentation as DBImageAugmentation,
    LabelMapper as DBLabelMapper,
    Model as DBModel,
    ModelCategory as DBModelCategory,
    ObjectDetectionEvalResult as DBDetectionResult,
    ObjectDetectionGroundTruth as DBDetectionGroundTruth,
    ObjectDetectionRun as DBRun,
    SampleImage,
    Subset as DBSubset,
    SubsetImage,
    create_db_and_tables,
    get_augmentation,
    get_dataset_categories,
    get_datasets,
    get_label_mapper,
    get_model_categories,
    get_models,
    get_object_detection_run,
    get_sample_images,
    query_detection_ground_truth,
    query_detection_result,
)
from ddmd_demonstrator.task.object_detection import (
    EvaluationImage,
    ModelInfo,
    ObjectDetectionModel,
    ObjectDetectionResult,
)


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


def _store_sample_images(
    session: Session,
    dataset: ObjectDetectionDataset,
    db_dataset: DBDataset,
    sample_image_count: int = 10,
) -> None:
    assert db_dataset.id is not None

    existing_sample_image_ids: set[str] = {
        img.image_id for img in get_sample_images(session, db_dataset)
    }

    rng = np.random.default_rng(seed=0xC0FFEE)
    indices = rng.integers(low=0, high=len(dataset), size=sample_image_count)

    for idx in indices:
        img, _ground_truth = dataset[idx]
        if img.id not in existing_sample_image_ids:
            db_img = SampleImage(
                image_id=img.id, content=img.content, dataset_id=db_dataset.id
            )
            session.add(db_img)

    session.commit()


def _store_image_augmentation_information(
    session: Session, augmentation: ImageAugmentation
) -> DBImageAugmentation:
    if existing_augmentation := get_augmentation(
        session, augmentation.get_name(), augmentation.parameter
    ):
        return existing_augmentation

    else:
        db_aug = DBImageAugmentation(
            name=augmentation.get_name(),
            parameter=augmentation.parameter,
            parameter_name=augmentation.parameter_name,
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


def _store_dataset_subset_information(
    session: Session, dataset: ObjectDetectionDataset, db_dataset: DBDataset
) -> None:
    assert db_dataset.id is not None

    existing_subset_names = {s.name for s in db_dataset.subsets}
    for subset in dataset.get_subsets():
        if subset.name not in existing_subset_names:
            db_subset = DBSubset(
                name=subset.name,
                dataset_id=db_dataset.id,
            )
            session.add(db_subset)
            session.commit()
            session.refresh(db_subset)

            assert db_subset.id is not None

            for img_id in subset.ids:
                session.add(SubsetImage(image_id=img_id, subset_id=db_subset.id))

        session.commit()


def _store_dataset_category_information(
    session: Session, dataset: ObjectDetectionDataset, db_dataset: DBDataset
) -> dict[int, DBDatasetCategory]:
    assert db_dataset.id is not None

    existing_categories = get_dataset_categories(session, dataset=db_dataset)
    existing_category_codes = {cat.code for cat in existing_categories}
    for cat in dataset.get_categories():
        db_cat = DBDatasetCategory(
            dataset_id=db_dataset.id, name=cat.description, code=cat.code
        )
        if db_cat.code not in existing_category_codes:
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
    existing_category_codes = {cat.code for cat in existing_categories}
    for cat in model.get_categories():
        db_cat = DBModelCategory(
            model_id=db_model.id, name=cat.description, code=cat.code
        )
        if db_cat.code not in existing_category_codes:
            session.add(db_cat)

    session.commit()
    return {cat.code: cat for cat in get_model_categories(session, model=db_model)}


def _store_run_information(
    session: Session,
    model: DBModel,
    dataset: DBDataset,
    augmentation: DBImageAugmentation,
    label_mapper_name: str,
) -> DBRun:
    assert model.id is not None
    assert dataset.id is not None
    assert augmentation.id is not None
    if (
        existing_run := get_object_detection_run(
            session, model=model, dataset=dataset, augmentation=augmentation
        )
    ) is not None:
        return existing_run

    else:
        mapper = get_label_mapper(session, label_mapper_name)
        if mapper is None:
            mapper = DBLabelMapper(name=label_mapper_name)
            session.add(mapper)
            session.commit()
            session.refresh(mapper)

        assert mapper.id is not None

        run = DBRun(
            model_id=model.id,
            dataset_id=dataset.id,
            augmentation_id=augmentation.id,
            label_mapper_id=mapper.id,
        )
        session.add(run)
        session.commit()
        session.refresh(run)

        return run


def _store_object_detection_results(
    session: Session,
    results: Sequence[ObjectDetectionResult],
    *,
    image_id: str,
    run: DBRun,
    db_categories: dict[int, DBModelCategory],
) -> None:
    assert run.id is not None

    if results:
        for i, res in enumerate(results):
            cat_id = db_categories[res.label.code].id
            assert cat_id is not None
            assert isinstance(res.confidence, float)
            db_res = DBDetectionResult(
                image_id=image_id,
                run_id=run.id,
                index=i,
                category_id=cat_id,
                confidence=res.confidence,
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
            run_id=run.id,
            index=None,
            category_id=None,
            confidence=None,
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
                category_id=cat_id,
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
            category_id=None,
            bbox_x=None,
            bbox_y=None,
            bbox_h=None,
            bbox_w=None,
        )
        session.add(db_res)
        session.commit()


def _prepare_images(
    img: EvaluationImage, augmentation: ImageAugmentation
) -> dict[str, Any]:
    return augmentation(img).model_dump()


def _run_inference_single_augmentation(
    session: Session,
    dataset: ObjectDetectionDataset,
    augmentation: ImageAugmentation,
    model: ObjectDetectionModel,
    sample_image_count: int = 10,
    *,
    label_mapper_name: str,
) -> None:
    """Evaluate the model on the dataset."""
    db_ds = _store_general_dataset_information(session, dataset)
    _store_sample_images(session, dataset, db_ds, sample_image_count=sample_image_count)
    _store_dataset_subset_information(session, dataset, db_ds)

    db_augment = _store_image_augmentation_information(session, augmentation)

    db_model = _store_model_information(session, model.get_modelinfo())
    db_dataset_categories = _store_dataset_category_information(session, dataset, db_ds)
    db_model_categories = _store_model_category_information(session, model, db_model)

    db_run = _store_run_information(
        session, db_model, db_ds, db_augment, label_mapper_name
    )

    assert db_ds.id is not None
    assert db_model.id is not None

    inferred_image_ids: set[str] = {
        res.image_id
        for res in query_detection_result(
            session,
            run=db_run,
        )
    }

    ground_truth_already_stored_image_ids: set[str] = {
        res.image_id
        for res in query_detection_ground_truth(
            session,
            dataset=db_ds,
        )
    }

    with Pool(min(4, model.batchsize)) as pool:
        # run batchwise inference
        for image_batch, model_targets in tqdm(
            batch(
                dataset,
                batchsize=model.batchsize,
                input_filter=lambda image: image.id not in inferred_image_ids,
            ),
            total=ceil(len(dataset) / model.batchsize),
            desc=f"model={db_model.shortname}, dataset={
                dataset.shortname
            }, augmentation={augmentation}",
        ):
            assert image_batch, "no images in batch"
            data = json.dumps(
                list(pool.map(augmentation, image_batch)), default=pydantic_encoder
            ).encode("ascii")
            preds = model.run_bytes(data)

            # iterate over batch
            for image, predictions, ground_truths in zip(
                image_batch, preds, model_targets, strict=True
            ):
                # add model results
                _store_object_detection_results(
                    session,
                    predictions,
                    image_id=image.id,
                    run=db_run,
                    db_categories=db_model_categories,
                )

                # add ground truth
                if image.id not in ground_truth_already_stored_image_ids:
                    _store_object_detection_ground_truth(
                        session,
                        ground_truths,
                        image_id=image.id,
                        dataset=db_ds,
                        db_categories=db_dataset_categories,
                    )


def run_inference(config: ObjectDetectionConfig) -> None:
    """Run object detection inference on all models and datasets.

    Raises:
        RuntimeError: if models, datasets or augmentations specified in the config
                      can not be found
    """
    # check datasets are available
    for dataset_name in config.inference_config.datasets:
        if dataset_name not in datasets:
            msg = f"Dataset `{dataset_name}` could not be found in dataset registry"
            raise RuntimeError(msg)

    # check models are available
    for model_cfg in config.inference_config.model_configs:
        try:
            info = ObjectDetectionModel(url=model_cfg.url).get_modelinfo()

        except Exception as ex:
            msg = " ".join(
                [
                    f"Error requesting model info from model at `{model_cfg.url}`.",
                    "Make sure the model base url is correct and the server is running",
                ]
            )
            raise RuntimeError(msg) from ex

        else:
            # check if label mapping is configured for all datasets
            for ds_name in config.inference_config.datasets:
                get_mapper_name(
                    dataset_name=ds_name,
                    model_name=info.longname,
                    mapper_cfgs=config.mapper_configs,
                )

    # check augmentations are available
    for aug_cfg in config.inference_config.augmentation_configs:
        if aug_cfg.name not in image_augmentations:
            msg = f"Augmentation `{
                aug_cfg.name
            }` could not be found in image augmentations registry"
            raise RuntimeError(msg)

    engine = create_engine("sqlite:///database.db")
    create_db_and_tables(engine)
    with Session(engine) as session:
        aug_cfgs: list[tuple[str, float | None]] = [
            (cfg.name, param)
            for cfg in config.inference_config.augmentation_configs
            for param in ([None] if cfg.parameter is None else cfg.parameter)
        ]
        for model_cfg, dataset_name, (
            augmentation_name,
            augmentation_parameter,
        ) in tqdm(
            product(
                config.inference_config.model_configs,
                config.inference_config.datasets,
                aug_cfgs,
            ),
            desc="Inference Overall Progress:",
            position=1,
            total=len(config.inference_config.model_configs)
            * len(config.inference_config.datasets)
            * len(aug_cfgs),
        ):
            model = ObjectDetectionModel(
                url=model_cfg.url, batchsize=model_cfg.batchsize
            )
            dataset_init_args = config.dataset_configs[dataset_name]
            dataset = datasets[dataset_name](**dataset_init_args)
            assert isinstance(dataset, ObjectDetectionDataset), (
                "dataset must be an ObjectDetectionDataset"
            )
            augmentation = image_augmentations[augmentation_name](
                augmentation_parameter
            )

            _run_inference_single_augmentation(
                session,
                dataset,
                augmentation,
                model,
                sample_image_count=config.inference_config.sample_image_count,
                label_mapper_name=get_mapper_name(
                    dataset_name=dataset.longname,
                    model_name=model.get_modelinfo().longname,
                    mapper_cfgs=config.mapper_configs,
                ),
            )

        # evaluate runs
        e = Evaluator(session)
        for run in tqdm(e.list_runs(), desc="Evaluation"):
            try:
                e.evaluate(run)

                # evaluate subsets
                for sub in run.dataset.subsets:
                    e.evaluate(run, sub)

            except Exception as ex:
                print(ex)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Interference script for ddmd demonstrator")
    parser.add_argument("--config", help="configuration file to use")

    args = parser.parse_args()

    cfg = ObjectDetectionConfig.load(args.config)
    run_inference(cfg)
