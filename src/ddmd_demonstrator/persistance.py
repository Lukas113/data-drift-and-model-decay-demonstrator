"""Persistance functionality."""

from sqlalchemy import Engine

from sqlmodel import Field, SQLModel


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
    model_id: int = Field(foreign_key="model.id")
    dataset_id: int = Field(foreign_key="dataset.id")
    label: int = Field(foreign_key="category.id")


def create_db_and_tables(engine: Engine) -> None:
    """Create database and database tables."""
    SQLModel.metadata.create_all(engine)
