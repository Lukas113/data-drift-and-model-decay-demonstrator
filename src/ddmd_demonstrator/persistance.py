"""Persistance functionality."""

from datetime import datetime

from more_itertools import first
from sqlalchemy import Engine
from sqlmodel import Field, Session, SQLModel, select


class DatasetCategory(SQLModel, table=True):
    """Class to store category information of a classification dataset to DB."""

    id: int | None = Field(default=None, primary_key=True)
    dataset_id: int = Field(foreign_key="dataset.id")
    name: str
    code: int


class ModelCategory(SQLModel, table=True):
    """Class to store category information of a classification model to DB."""

    id: int | None = Field(default=None, primary_key=True)
    model_id: int = Field(foreign_key="model.id")
    name: str
    code: int


class Model(SQLModel, table=True):
    """Class to store model information to DB."""

    id: int | None = Field(default=None, primary_key=True)
    shortname: str
    longname: str


class ImageAugmentation(SQLModel, table=True):
    """Class to store augmentation information to DB."""

    id: int | None = Field(default=None, primary_key=True)
    name: str
    strength: float | None = None


class Dataset(SQLModel, table=True):
    """Class to store dataset information to DB."""

    id: int | None = Field(default=None, primary_key=True)
    shortname: str
    longname: str


class ObjectDetectionEvalResult(SQLModel, table=True):
    """Class to store object detection task results in DB."""

    id: int | None = Field(default=None, primary_key=True)
    timestamp: datetime = Field(default_factory=datetime.now)
    image_id: str
    model_id: int = Field(foreign_key="model.id")
    dataset_id: int = Field(foreign_key="dataset.id")
    augmentation_id: int = Field(foreign_key="imageaugmentation.id")
    label: int | None = Field(foreign_key="modelcategory.id")
    """category label, can be `None` for images with no bounding boxes"""
    index: int | None
    """index of the bounding box, can be `None` for images with no bounding boxes"""

    bbox_x: float | None
    bbox_y: float | None
    bbox_w: float | None
    bbox_h: float | None


class ObjectDetectionGroundTruth(SQLModel, table=True):
    """Class to store object detection ground truths in DB."""

    id: int | None = Field(default=None, primary_key=True)
    image_id: str
    dataset_id: int = Field(foreign_key="dataset.id")
    """identifier of an augmentation, `None` for ground truth"""
    label: int | None = Field(foreign_key="datasetcategory.id")
    """category label, can be `None` for images with no bounding boxes"""
    index: int | None
    """index of the bounding box, can be `None` for images with no bounding boxes"""

    bbox_x: float | None
    bbox_y: float | None
    bbox_w: float | None
    bbox_h: float | None


def create_db_and_tables(engine: Engine) -> None:
    """Create database and database tables."""
    SQLModel.metadata.create_all(engine)


def get_datasets(session: Session, longname: str | None = None) -> list[Dataset]:
    """Get datasets from DB.

    Args:
        session: DB session
        longname: longname to select datasets by. If left empty, all datasets will be
                  returned.

    Returns:
        all matching datasets
    """
    stmt = select(Dataset)
    if longname is not None:
        stmt = stmt.where(Dataset.longname == longname)

    result = session.exec(stmt)
    return list(result)


def get_models(session: Session, longname: str | None = None) -> list[Model]:
    """Get models from DB.

    Args:
        session: DB session
        longname: longname to select model by. If left empty, all models will be
                  returned.

    Returns:
        all matching models
    """
    stmt = select(Model)
    if longname is not None:
        stmt = stmt.where(Model.longname == longname)

    result = session.exec(stmt)
    return list(result)


def get_dataset_categories(
    session: Session, dataset: Dataset | None = None
) -> list[DatasetCategory]:
    """Get categories from DB.

    Args:
        session: DB session
        dataset: Dataset to filter categories by. If left empty, all categories will be
                  returned.

    Returns:
        all categories or all categories of the respective dataset
    """
    stmt = select(DatasetCategory)
    if dataset is not None:
        assert dataset.id is not None, (
            "Commit the dataset to database before using it for queries"
        )
        stmt = stmt.where(DatasetCategory.dataset_id == dataset.id)

    result = session.exec(stmt)
    return list(result)


def get_model_categories(
    session: Session, model: Model | None = None
) -> list[ModelCategory]:
    """Get categories from DB.

    Args:
        session: DB session
        model: Model to filter categories by. If left empty, all categories will be
                  returned.

    Returns:
        all categories or all categories of the respective dataset
    """
    stmt = select(ModelCategory)
    if model is not None:
        assert model.id is not None, (
            "Commit the dataset to database before using it for queries"
        )
        stmt = stmt.where(ModelCategory.model_id == model.id)

    result = session.exec(stmt)
    return list(result)


def get_augmentation(
    session: Session,
    name: str,
    parameter: float | None,
) -> ImageAugmentation | None:
    """Get single augmentation from DB.

    Args:
        session: DB session
        name: name of the augmentation
        parameter: strength of the augmentation

    Returns:
        one single augmentation or None
    """
    stmt = select(ImageAugmentation).where(
        ImageAugmentation.name == name,
        ImageAugmentation.strength == parameter,
    )
    return first(session.exec(stmt), None)


def get_augmentations(session: Session) -> list[ImageAugmentation]:
    """Get augmentations from DB.

    Args:
        session: DB session

    Returns:
        all augmentations
    """
    stmt = select(ImageAugmentation)
    result = session.exec(stmt)
    return list(result)


def query_detection_result(
    session: Session,
    model: Model,
    dataset: Dataset,
    augmentation: ImageAugmentation,
    image_id: str | None = None,
) -> list[ObjectDetectionEvalResult]:
    """Get object detection results from DB.

    Args:
        session: DB session
        model: model to select results for
        dataset: dataset to select results for
        augmentation: augmentation to select results for
        image_id: image_id to select (this is not a DB key but an identifier given by
                  the dataset)

    Returns:
        all results matching the criteria
    """
    stmt = select(ObjectDetectionEvalResult).where(
        ObjectDetectionEvalResult.model_id == model.id,
        ObjectDetectionEvalResult.dataset_id == dataset.id,
        ObjectDetectionEvalResult.augmentation_id == augmentation.id,
    )

    if image_id is not None:
        stmt = stmt.where(
            ObjectDetectionEvalResult.image_id == image_id,
        )

    return list(session.exec(stmt))


def query_detection_ground_truth(
    session: Session,
    dataset: Dataset,
    image_id: str | None = None,
) -> list[ObjectDetectionGroundTruth]:
    """Get object detection ground truth from DB.

    Args:
        session: DB session
        dataset: dataset to select results for
        image_id: image_id to select (this is not a DB key but an identifier given by
                  the dataset)

    Returns:
        all results matching the criteria
    """
    stmt = select(ObjectDetectionGroundTruth).where(
        ObjectDetectionGroundTruth.dataset_id == dataset.id,
    )

    if image_id is not None:
        stmt = stmt.where(
            ObjectDetectionGroundTruth.image_id == image_id,
        )

    return list(session.exec(stmt))
