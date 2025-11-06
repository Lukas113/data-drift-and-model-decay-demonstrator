"""Main evaluation script."""

from math import ceil

from more_itertools import one
from tqdm import tqdm
import json
from pydantic.json import pydantic_encoder
from httpx import Headers

from pathlib import Path
from ddmd_demonstrator.dataset import (
    Coco128Dataset,
    DemonstratorDataset,
    ObjectDetectionDataset,
    batch,
)
from ddmd_demonstrator.persistance import (
    get_datasets,
    Dataset as DBDataset,
    create_db_and_tables,
    get_models,
    get_dataset_categories,
    get_model_categories,
    Model as DBModel,
    ObjectDetectionEvalResult as DBDetectionResult,
    ModelCategory as DBModelCategory,
    DatasetCategory as DBDatasetCategory,
    query_detection_result,
)
from sqlmodel import Session, create_engine
import httpx
from pydantic import TypeAdapter

from ddmd_demonstrator.tasks import (
    Category,
    ModelInfo,
    EvaluationImage,
    ObjectDetectionResult,
)

from collections.abc import Sequence


class ObjectDetectionModel:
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

    def get_categories(self) -> list[Category]:
        """List all categories the model can output."""
        response = httpx.get(self.url + "/categories")
        response.raise_for_status()

        adapter = TypeAdapter(list[Category])
        result = adapter.validate_python(response.json())
        return result

    def run(
        self, it: Sequence[EvaluationImage]
    ) -> Sequence[Sequence[ObjectDetectionResult]]:
        """Run inference for a batch of data."""
        data = json.dumps(it, default=pydantic_encoder).encode("ascii")
        headers = Headers({"Content-Type": "application/json"})
        response = httpx.post(self.url + "/run", content=data, headers=headers)
        response.raise_for_status()

        adapter = TypeAdapter(list[list[ObjectDetectionResult]])
        result = adapter.validate_python(response.json())
        return result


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
    model: DBModel | None,
    dataset: DBDataset,
    db_categories: dict[int, DBDatasetCategory] | dict[int, DBModelCategory],
) -> None:
    assert dataset.id is not None
    model_id = model.id if model is not None else None
    if results:
        for i, res in enumerate(results):
            cat_id = db_categories[res.label.code].id
            assert cat_id is not None
            db_res = DBDetectionResult(
                image_id=image_id,
                model_id=model_id,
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
        # no bounding boxes in ground truth
        db_res = DBDetectionResult(
            image_id=image_id,
            model_id=model_id,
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
    model: ObjectDetectionModel,
) -> None:
    """Evaluate the model on the dataset."""
    db_ds = _store_general_dataset_information(session, dataset)
    db_model = _store_model_information(session, model.get_modelinfo())
    db_dataset_categories = _store_dataset_category_information(session, dataset, db_ds)
    db_model_categories = _store_model_category_information(session, model, db_model)

    assert db_ds.id is not None
    assert db_model.id is not None

    # run batchwise inference
    bs = 10
    for image_batch, model_targets in tqdm(
        batch(dataset, batchsize=bs), total=ceil(len(dataset) / bs)
    ):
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
                model=None,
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
                db_categories=db_model_categories,
            )


def main() -> None:
    """Main method."""
    model = ObjectDetectionModel(url="http://localhost:5000/yolo11s")
    dataset = Coco128Dataset(
        root=Path("data/COCO128/val2017/"),
        annotations_path=Path("data/COCO128/annotations/instances_val2017.json"),
    )
    engine = create_engine("sqlite:///test.db")
    create_db_and_tables(engine)
    with Session(engine) as session:
        evaluate_object_detection(
            session,
            dataset,
            model,
        )

        # query db to check results
        db_model = one(get_models(session, longname=model.get_modelinfo().longname))
        db_dataset = one(get_datasets(session, longname=dataset.longname))

        results = query_detection_result(
            session,
            model=db_model,
            dataset=db_dataset,
        )

        for r in results:
            print(r)


if __name__ == "__main__":
    main()
