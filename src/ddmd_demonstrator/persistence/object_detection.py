"""Persistance functionality for object detection."""

from collections.abc import Mapping
from datetime import datetime
from io import BytesIO
from typing import Final

from more_itertools import first, one
from PIL import Image, ImageDraw
from PIL.Image import Image as PILImage
from PIL.ImageFont import ImageFont as PILImageFont
from sqlalchemy import Engine
from sqlalchemy.orm import registry
from sqlmodel import (
    Column,
    Field,
    LargeBinary,
    Relationship,
    Session,
    SQLModel as _SQLModel,
    select,
)

from ddmd_demonstrator.augmentations.image import augmentations as image_augmentations
from ddmd_demonstrator.label_mapping import mappers

OBJECT_DETECTION_REGISTRY: Final = registry()


class SQLModel(_SQLModel, registry=OBJECT_DETECTION_REGISTRY):
    """Base class for object detection orm mapping."""


class DatasetCategory(SQLModel, table=True):
    """Class to store category information of a classification dataset to DB."""

    id: int | None = Field(default=None, primary_key=True)
    dataset_id: int = Field(foreign_key="dataset.id")
    name: str
    code: int

    dataset: "Dataset" = Relationship(back_populates="categories")
    ground_truths: list["ObjectDetectionGroundTruth"] = Relationship(
        back_populates="category"
    )


class ModelCategory(SQLModel, table=True):
    """Class to store category information of a classification model to DB."""

    id: int | None = Field(default=None, primary_key=True)
    model_id: int = Field(foreign_key="model.id")
    name: str
    code: int

    model: "Model" = Relationship(back_populates="categories")
    results: list["ObjectDetectionEvalResult"] = Relationship(back_populates="category")


class Model(SQLModel, table=True):
    """Class to store model information to DB."""

    id: int | None = Field(default=None, primary_key=True)
    shortname: str
    longname: str = Field(unique=True)

    runs: list["ObjectDetectionRun"] = Relationship(back_populates="model")
    categories: list[ModelCategory] = Relationship(back_populates="model")


class SampleImage(SQLModel, table=True):
    """Class to store sample images of datasets to DB."""

    id: int | None = Field(default=None, primary_key=True)
    dataset_id: int = Field(foreign_key="dataset.id")
    image_id: str
    content: bytes = Field(sa_column=Column(LargeBinary))

    dataset: "Dataset" = Relationship(back_populates="sample_images")

    def decode(self) -> PILImage:
        """Decode content as PIL image.

        Returns:
            decoded image
        """
        with BytesIO(self.content) as buffer:
            return Image.open(buffer).copy()


class ImageAugmentation(SQLModel, table=True):
    """Class to store augmentation information to DB."""

    id: int | None = Field(default=None, primary_key=True)
    name: str
    parameter: float | None = None
    parameter_name: str

    runs: list["ObjectDetectionRun"] = Relationship(back_populates="augmentation")

    def apply(self, image: SampleImage | PILImage) -> PILImage:
        """Apply the augmentation on an image.

        This method is intended for sample images only. It is not optimized for
        performance.

        Args:
            image: the sample image to apply the augmentation to

        Returns:
            image with the augmentation applied
        """
        if isinstance(image, SampleImage):
            image = image.decode()

        impl = image_augmentations[self.name](self.parameter)
        return impl.apply(image)

    def __str__(self) -> str:
        return (
            f"{self.name} ({self.parameter_name}={self.parameter})"
            if self.parameter is not None
            else self.name
        )


class SubsetImage(SQLModel, table=True):
    """Class to store image-subset-relation information to DB.

    Each row of this table represents one specific image belonging to one specific
    subset. I.e. if an image is in multiple subsets there will be multiple instances of
    this class with the same image_id.
    """

    id: int | None = Field(default=None, primary_key=True)
    image_id: str
    """identifier given by the dataset, not the database"""
    subset_id: int = Field(foreign_key="subset.id")
    subset: "Subset" = Relationship(back_populates="images")


class Subset(SQLModel, table=True):
    """Class to store dataset subset information to DB."""

    id: int | None = Field(default=None, primary_key=True)
    name: str

    dataset_id: int = Field(foreign_key="dataset.id")
    dataset: "Dataset" = Relationship(back_populates="subsets")

    images: list[SubsetImage] = Relationship(back_populates="subset")
    results: list["SubsetResult"] = Relationship(back_populates="subset")


class SubsetResult(SQLModel, table=True):
    """Class to store subset results to DB."""

    id: int | None = Field(default=None, primary_key=True)

    subset_id: int = Field(foreign_key="subset.id")
    subset: Subset = Relationship(back_populates="results")

    run_id: int = Field(foreign_key="objectdetectionrun.id")
    run: "ObjectDetectionRun" = Relationship(back_populates="subset_results")

    map50_mean: float
    map50_std: float


class Dataset(SQLModel, table=True):
    """Class to store dataset information to DB."""

    id: int | None = Field(default=None, primary_key=True)
    shortname: str
    longname: str = Field(unique=True)

    runs: list["ObjectDetectionRun"] = Relationship(back_populates="dataset")
    ground_truths: list["ObjectDetectionGroundTruth"] = Relationship(
        back_populates="dataset"
    )
    categories: list[DatasetCategory] = Relationship(back_populates="dataset")
    sample_images: list["SampleImage"] = Relationship(back_populates="dataset")
    subsets: list[Subset] = Relationship(back_populates="dataset")


class LabelMapper(SQLModel, table=True):
    """Class to store label mapping information to DB."""

    id: int | None = Field(default=None, primary_key=True)
    name: str = Field(unique=True)

    def get(self, dataset: Dataset, model: Model) -> Mapping[int, int | None]:
        """Get the actual mapping.

        Args:
            dataset: the dataset to map to
            model: the model to map categories for

        Returns:
            mapping from model category codes to dataset category codes
        """
        return mappers[self.name](dataset, model)


class ObjectDetectionRun(SQLModel, table=True):
    """Class to store run information in DB.

    A run is characterized by a model, a dataset and an augmentation
    """

    id: int | None = Field(default=None, primary_key=True)

    model_id: int = Field(foreign_key="model.id")
    model: Model = Relationship(back_populates="runs")

    dataset_id: int = Field(foreign_key="dataset.id")
    dataset: Dataset = Relationship(back_populates="runs")

    augmentation_id: int = Field(foreign_key="imageaugmentation.id")
    augmentation: ImageAugmentation = Relationship(back_populates="runs")

    map50_mean: float | None = None
    map50_std: float | None = None

    label_mapper_id: int = Field(foreign_key="labelmapper.id")
    label_mapper: LabelMapper = Relationship()

    results: list["ObjectDetectionEvalResult"] = Relationship(back_populates="run")
    subset_results: list[SubsetResult] = Relationship(back_populates="run")

    def __str__(self) -> str:
        return " ".join(
            [
                f"Run id={self.id} with model={self.model.shortname}",
                f"on dataset={self.dataset.shortname}",
                f"and augmentation={self.augmentation}",
            ]
        )


class ObjectDetectionEvalResult(SQLModel, table=True):
    """Class to store object detection task results in DB."""

    id: int | None = Field(default=None, primary_key=True)
    timestamp: datetime = Field(default_factory=datetime.now)
    image_id: str
    run_id: int = Field(index=True, foreign_key="objectdetectionrun.id")

    category_id: int | None = Field(foreign_key="modelcategory.id")
    """category label, can be `None` for images with no bounding boxes"""
    category: ModelCategory | None = Relationship(back_populates="results")

    index: int | None
    """index of the bounding box, can be `None` for images with no bounding boxes"""

    confidence: float | None
    bbox_x: float | None
    """x coordinate (left) of top left corner"""
    bbox_y: float | None
    """y coordinate (top) of top left corner"""
    bbox_w: float | None
    bbox_h: float | None

    run: ObjectDetectionRun = Relationship(back_populates="results")

    def draw(
        self,
        image: PILImage,
        color: str | tuple[int, int, int],
        font: PILImageFont | None = None,
    ) -> PILImage:
        """Draw the result on an image.

        Args:
            image: image to draw the result on
            color: color to draw the result
            font: font for text

        Returns:
            a new image (or the same image if the result is not a detection)
        """
        return _draw_detection(self, image, color, font)


class ObjectDetectionGroundTruth(SQLModel, table=True):
    """Class to store object detection ground truths in DB."""

    id: int | None = Field(default=None, primary_key=True)
    image_id: str
    dataset_id: int = Field(foreign_key="dataset.id")
    """identifier of an augmentation, `None` for ground truth"""

    category_id: int | None = Field(foreign_key="datasetcategory.id")
    """category label, can be `None` for images with no bounding boxes"""
    category: DatasetCategory | None = Relationship(back_populates="ground_truths")

    index: int | None
    """index of the bounding box, can be `None` for images with no bounding boxes"""

    bbox_x: float | None
    bbox_y: float | None
    bbox_w: float | None
    bbox_h: float | None

    dataset: Dataset = Relationship(back_populates="ground_truths")

    def draw(
        self,
        image: PILImage,
        color: str | tuple[int, int, int],
        font: PILImageFont | None = None,
    ) -> PILImage:
        """Draw the ground truth on an image.

        Args:
            image: image to draw the ground truth on
            color: color to draw the ground truth
            font: font for text

        Returns:
            a new image (or the same image if the ground truth is not a detection)
        """
        return _draw_detection(self, image, color, font)


def _draw_detection(
    d: ObjectDetectionGroundTruth | ObjectDetectionEvalResult,
    /,
    image: PILImage,
    color: str | tuple[int, int, int],
    font: PILImageFont | None = None,
) -> PILImage:
    """Draw the detection on an image.

    Args:
        d: detection to draw
        image: image to draw the detection on
        color: color to draw the detection
        font: font for text

    Returns:
        a new image (or the same image if the detection is empty)
    """
    if (
        d.bbox_x is None
        or d.bbox_y is None
        or d.bbox_w is None
        or d.bbox_h is None
        or d.category is None
    ):
        return image

    result = image.copy()
    draw = ImageDraw.Draw(result)
    draw.rectangle(
        xy=(
            d.bbox_x,
            d.bbox_y,
            d.bbox_x + d.bbox_w,
            d.bbox_y + d.bbox_h,
        ),
        width=3,
        outline=color,
    )
    cat_name = d.category.name
    draw.text(
        xy=(d.bbox_x, d.bbox_y),
        text=f"{cat_name} ({d.confidence:.2f})"
        if isinstance(d, ObjectDetectionEvalResult)
        else cat_name,
        fill=color,
        font=font,
    )

    return result


def create_db_and_tables(engine: Engine) -> None:
    """Create database and database tables."""
    tables = list(OBJECT_DETECTION_REGISTRY.metadata.tables.values())
    SQLModel.metadata.create_all(engine, tables)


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


def get_label_mapper(session: Session, name: str) -> LabelMapper | None:
    """Get single label mapper from DB.

    Args:
        session: DB session
        name: name of the mapper

    Returns:
        one single lable mapper or None
    """
    stmt = select(LabelMapper).where(LabelMapper.name == name)
    results: list[LabelMapper] = list(session.exec(stmt))
    return first(results, None)


def get_augmentation(
    session: Session,
    name: str,
    parameter: float | None,
) -> ImageAugmentation | None:
    """Get single augmentation from DB.

    Args:
        session: DB session
        name: name of the augmentation
        parameter: parameter of the augmentation

    Returns:
        one single augmentation or None
    """
    stmt = select(ImageAugmentation).where(
        ImageAugmentation.name == name,
        ImageAugmentation.parameter == parameter,
    )

    results: list[ImageAugmentation] = list(session.exec(stmt))
    return first(results, None)


def get_augmentations(
    session: Session, name: str | None = None
) -> list[ImageAugmentation]:
    """Get augmentations from DB.

    Args:
        session: DB session
        name: name of the augmentation

    Returns:
        all augmentations matching the criteria
    """
    stmt = select(ImageAugmentation)
    if name is not None:
        stmt = stmt.where(ImageAugmentation.name == name)

    result = session.exec(stmt)
    return list(result)


def get_sample_images(
    session: Session,
    dataset: Dataset | None = None,
) -> list[SampleImage]:
    """Get sample images from DB.

    Args:
        session: DB session
        dataset: the dataset to select images from

    Returns:
        all sample images or all sample images of the given dataset
    """
    stmt = select(SampleImage)

    if dataset is not None:
        stmt = stmt.where(SampleImage.dataset_id == dataset.id)

    result = session.exec(stmt)
    return list(result)


def query_detection_result(
    session: Session,
    run: ObjectDetectionRun,
    image_id: str | None = None,
) -> list[ObjectDetectionEvalResult]:
    """Get object detection results from DB.

    Args:
        session: DB session
        run: run to select results for
        image_id: image_id to select (this is not a DB key but an identifier given by
                  the dataset)

    Returns:
        all results matching the criteria
    """
    stmt = select(ObjectDetectionEvalResult).where(
        ObjectDetectionEvalResult.run_id == run.id,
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


def get_object_detection_runs(
    session: Session,
    model: Model | None = None,
    dataset: Dataset | None = None,
    augmentation: ImageAugmentation | None = None,
) -> list[ObjectDetectionRun]:
    """Get an object detection run from DB.

    Args:
        session: DB session
        model: model to select run by
        dataset: dataset to select run by
        augmentation: augmentation to select run by

    Returns:
        list of selected runs
    """
    stmt = select(ObjectDetectionRun)

    if dataset is not None:
        assert dataset.id is not None
        stmt = stmt.where(ObjectDetectionRun.dataset_id == dataset.id)

    if model is not None:
        assert model.id is not None
        stmt = stmt.where(ObjectDetectionRun.model_id == model.id)

    if augmentation is not None:
        assert augmentation.id is not None
        stmt = stmt.where(ObjectDetectionRun.augmentation_id == augmentation.id)

    return list(session.exec(stmt))


def get_object_detection_run(
    session: Session, model: Model, dataset: Dataset, augmentation: ImageAugmentation
) -> ObjectDetectionRun | None:
    """Get an object detection run from DB.

    Args:
        session: DB session
        model: model to select run by
        dataset: dataset to select run by
        augmentation: augmentation to select run by

    Returns:
        the selected run or None
    """
    return first(get_object_detection_runs(session, model, dataset, augmentation), None)


def get_model_by_id(session: Session, id: int) -> Model:
    """Get a model by its id.

    Args:
        session: DB session
        id: id of the model

    Returns:
        the model with the specified id
    """
    return one(session.exec(select(Model).where(Model.id == id)))


def get_dataset_by_id(session: Session, id: int) -> Dataset:
    """Get a dataset by its id.

    Args:
        session: DB session
        id: id of the dataset

    Returns:
        the dataset with the specified id
    """
    return one(session.exec(select(Dataset).where(Dataset.id == id)))


def get_image_augmentation_by_id(session: Session, id: int) -> ImageAugmentation:
    """Get an augmentation by its id.

    Args:
        session: DB session
        id: id of the augmentation

    Returns:
        the augmentation with the specified id
    """
    return one(
        session.exec(select(ImageAugmentation).where(ImageAugmentation.id == id))
    )


def delete_dataset(session: Session, dataset: Dataset) -> None:
    """Delete a dataset and all associated objects from DB."""
    with session.no_autoflush:
        for gt in dataset.ground_truths:
            session.delete(gt)

        for run in dataset.runs:
            for eval_res in run.results:
                session.delete(eval_res)

            for subset_res in run.subset_results:
                session.delete(subset_res)

            session.delete(run)

        for sample in dataset.sample_images:
            session.delete(sample)

        for cat in dataset.categories:
            session.delete(cat)

        for subset in dataset.subsets:
            session.delete(subset)

        session.delete(dataset)
        session.commit()
