"""Main evaluation script."""

from ddmd_demonstrator.dataset import DemonstratorDataset, ObjectDetectionDataset
from ddmd_demonstrator.persistance import (
    get_datasets,
    Dataset as DBDataset,
    get_models,
    get_categories,
    Model as DBModel,
    ObjectDetectionEvalResult as DBDetectionResult,
    Category as DBCategory,
)
from sqlmodel import Session
import httpx
from pydantic import TypeAdapter

from ddmd_demonstrator.tasks import ModelInfo, EvaluationImage, ObjectDetectionResult
from ddmd_demonstrator.utils import batch

from collections.abc import Sequence


class Model[T_in, T_out]:
    """REST client for model evaluation."""

    def __init__(self, url: str) -> None:
        """Create a new client.

        Args:
            url: base url of the model
        """
        super().__init__()
        self.url = url.rstrip("/")

    def get_modelinfo(self) -> ModelInfo:
        """Request model information."""
        response = httpx.get(self.url + "/info")
        response.raise_for_status()

        adapter = TypeAdapter(ModelInfo)
        return adapter.validate_python(response.json())

    def run(self, it: Sequence[T_in]) -> Sequence[Sequence[T_out]]:
        """Run inference for a batch of data."""
        response = httpx.post(self.url + "/run", json=it)
        response.raise_for_status()

        adapter = TypeAdapter(list[list[T_out]])
        return adapter.validate_python(response.json())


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


def _store_category_information(
    session: Session, dataset: ObjectDetectionDataset, db_dataset: DBDataset
) -> dict[int, DBCategory]:
    assert db_dataset.id is not None

    existing_categories = get_categories(session, dataset_id=db_dataset.id)
    for cat in dataset.get_categories():
        db_cat = DBCategory(
            dataset_id=db_dataset.id, name=cat.description, code=cat.code
        )
        if db_cat not in existing_categories:
            session.add(db_cat)

    session.commit()
    return {cat.code: cat for cat in get_categories(session, dataset_id=db_dataset.id)}


def _store_object_detection_results(
    session: Session,
    results: Sequence[ObjectDetectionResult],
    *,
    image_id: str,
    model_id: int | None,
    dataset_id: int,
    db_categories: dict[int, DBCategory],
) -> None:
    if results:
        for i, res in enumerate(results):
            cat_id = db_categories[res.label.code].id
            assert cat_id is not None
            db_res = DBDetectionResult(
                image_id=image_id,
                model_id=model_id,
                dataset_id=dataset_id,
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
        # no bounding boxes in ground truth
        db_res = DBDetectionResult(
            image_id=image_id,
            model_id=model_id,
            dataset_id=dataset_id,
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
    model: Model[EvaluationImage, ObjectDetectionResult],
) -> None:
    """Evaluate the model on the dataset."""
    db_ds = _store_general_dataset_information(session, dataset)
    db_model = _store_model_information(session, model.get_modelinfo())
    db_categories = _store_category_information(session, dataset, db_ds)

    assert db_ds.id is not None
    assert db_model.id is not None

    # run batchwise inference
    for image_batch, model_targets in batch(dataset, batchsize=10):
        preds = model.run(image_batch)

        # iterate over batch
        for image, predictions, ground_truths in zip(
            image_batch, preds, model_targets, strict=True
        ):
            # add ground truth
            _store_object_detection_results(
                session,
                ground_truths,
                image_id=image.id,
                model_id=None,
                dataset_id=db_ds.id,
                db_categories=db_categories,
            )

            _store_object_detection_results(
                session,
                predictions,
                image_id=image.id,
                model_id=db_model.id,
                dataset_id=db_ds.id,
                db_categories=db_categories,
            )
