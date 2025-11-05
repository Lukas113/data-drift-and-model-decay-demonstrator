"""Persistance functionality."""

from sqlalchemy import Engine

from sqlmodel import Field, SQLModel, Session, select


class Category(SQLModel, table=True):
    """Class to store category information of a classification task to DB."""

    id: int | None = Field(default=None, primary_key=True)
    dataset_id: int = Field(foreign_key="dataset.id")
    name: str
    code: int


class Model(SQLModel, table=True):
    """Class to store model information to DB."""

    id: int | None = Field(default=None, primary_key=True)
    shortname: str
    longname: str


class Dataset(SQLModel, table=True):
    """Class to store dataset information to DB."""

    id: int | None = Field(default=None, primary_key=True)
    shortname: str
    longname: str


class ObjectDetectionEvalResult(SQLModel, table=True):
    """Class to store object detection task results in DB."""

    id: int | None = Field(default=None, primary_key=True)
    image_id: str
    model_id: int | None = Field(foreign_key="model.id")
    """category label, can be `None` for ground truth"""
    dataset_id: int = Field(foreign_key="dataset.id")
    label: int | None = Field(foreign_key="category.id")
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


def get_categories(session: Session, dataset_id: int | None = None) -> list[Category]:
    """Get categories from DB.

    Args:
        session: DB session
        dataset_id: id to select dataset by. If left empty, all categories will be
                  returned.

    Returns:
        all categories or all categories of the respective dataset
    """
    stmt = select(Category)
    if dataset_id is not None:
        stmt = stmt.where(Category.dataset_id == dataset_id)

    result = session.exec(stmt)
    return list(result)


def query_detection_result(
    session: Session, image_id: str, model_id: int, dataset_id: int
) -> list[ObjectDetectionEvalResult]:
    """Get object detection results from DB.

    Args:
        session: DB session
        image_id: image_id to select (this is not a DB key but an identifier given by
                  the dataset
        model_id: model_id (foreign key) to select
        dataset_id: dataset_id (foreign key) to select

    Returns:
        all results matching the criteria
    """
    stmt = select(ObjectDetectionEvalResult).where(
        ObjectDetectionEvalResult.image_id == image_id,
        ObjectDetectionEvalResult.model_id == model_id,
        ObjectDetectionEvalResult.dataset_id == dataset_id,
    )

    return list(session.exec(stmt))
