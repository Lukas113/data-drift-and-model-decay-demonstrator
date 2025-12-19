"""Persistance functionality for text completion."""

from datetime import datetime
from functools import cache
from typing import Final

from more_itertools import first, one, only
from sqlalchemy import Engine
from sqlalchemy.orm import registry
from sqlmodel import (
    Field,
    Relationship,
    Session,
    SQLModel as _SQLModel,
    select,
)

from ddmd_demonstrator.augmentations.text import augmentations as text_augmentations

TEXT_COMPLETION_REGISTRY: Final = registry()


class SQLModel(_SQLModel, registry=TEXT_COMPLETION_REGISTRY):
    """Base class for text completion orm."""


class SampleSubsetLink(SQLModel, table=True):
    """Class to store sample-subset-relationship information to DB."""

    sample_id: int = Field(foreign_key="sample.id", primary_key=True)
    subset_id: int = Field(foreign_key="subset.id", primary_key=True)


class Sample(SQLModel, table=True):
    """Class to store sample information to DB."""

    id: int | None = Field(default=None, primary_key=True)
    sample_id: str
    text: str

    dataset_id: int = Field(foreign_key="dataset.id")
    dataset: "Dataset" = Relationship(back_populates="samples")

    subsets: list["Subset"] = Relationship(
        back_populates="samples", link_model=SampleSubsetLink
    )
    results: list["TextResult"] = Relationship(back_populates="sample")


class Subset(SQLModel, table=True):
    """Class to store dataset subset information to DB."""

    id: int | None = Field(default=None, primary_key=True)
    name: str

    dataset_id: int = Field(foreign_key="dataset.id")
    dataset: "Dataset" = Relationship(back_populates="subsets")

    samples: list[Sample] = Relationship(
        back_populates="subsets", link_model=SampleSubsetLink
    )
    results: list["SubsetResult"] = Relationship(back_populates="subset")


class SubsetResult(SQLModel, table=True):
    """Class to store subset results to DB."""

    id: int | None = Field(default=None, primary_key=True)

    subset_id: int = Field(foreign_key="subset.id")
    subset: Subset = Relationship(back_populates="results")

    run_id: int = Field(foreign_key="run.id")
    run: "Run" = Relationship(back_populates="subset_results")

    top_1_acc_mean: float
    top_1_acc_std: float
    top_k_acc_mean: float
    top_k_acc_std: float
    k: int


class Dataset(SQLModel, table=True):
    """Class to store dataset information to DB."""

    id: int | None = Field(default=None, primary_key=True)
    shortname: str
    longname: str = Field(unique=True)

    runs: list["Run"] = Relationship(back_populates="dataset")
    subsets: list[Subset] = Relationship(back_populates="dataset")
    samples: list[Sample] = Relationship(back_populates="dataset")


class Model(SQLModel, table=True):
    """Class to store model information to DB."""

    id: int | None = Field(default=None, primary_key=True)
    shortname: str
    longname: str = Field(unique=True)

    runs: list["Run"] = Relationship(back_populates="model")


class Augmentation(SQLModel, table=True):
    """Class to store augmentation information to DB."""

    id: int | None = Field(default=None, primary_key=True)
    name: str
    parameter: float | None = None
    parameter_name: str

    runs: list["Run"] = Relationship(back_populates="augmentation")

    def apply(self, text: str) -> str:
        """Apply the augmentation on a text sample.

        Args:
            text: the sample text to apply the augmentation to

        Returns:
            text with the augmentation applied
        """
        impl = text_augmentations[self.name](self.parameter)
        return impl(text)

    def __str__(self) -> str:
        return (
            f"{self.name} ({self.parameter_name}={self.parameter})"
            if self.parameter is not None
            else self.name
        )


class Run(SQLModel, table=True):
    """Class to store run information in DB.

    A run is characterized by a model, a dataset and an augmentation
    """

    id: int | None = Field(default=None, primary_key=True)

    model_id: int = Field(foreign_key="model.id")
    model: Model = Relationship(back_populates="runs")

    dataset_id: int = Field(foreign_key="dataset.id")
    dataset: Dataset = Relationship(back_populates="runs")

    augmentation_id: int = Field(foreign_key="augmentation.id")
    augmentation: Augmentation = Relationship(back_populates="runs")

    top_1_acc_mean: float | None = None
    top_1_acc_std: float | None = None
    top_k_acc_mean: float | None = None
    top_k_acc_std: float | None = None
    k: int | None = None

    results: list["TextResult"] = Relationship(back_populates="run")
    subset_results: list[SubsetResult] = Relationship(back_populates="run")

    def __str__(self) -> str:
        return " ".join(
            [
                f"Run id={self.id} with model={self.model.shortname}",
                f"on dataset={self.dataset.shortname}",
                f"and augmentation={self.augmentation}",
            ]
        )


class Token(SQLModel, table=True):
    """Class to store LLM tokens."""

    id: int | None = Field(default=None, primary_key=True)
    model_id: int = Field(foreign_key="model.id")
    token_str: str

    results: list["TokenResult"] = Relationship(back_populates="correct_token")


class TokenProbability(SQLModel, table=True):
    """Class to store LLM token probabilities."""

    id: int | None = Field(default=None, primary_key=True)

    token_id: int = Field(foreign_key="token.id")
    token: Token = Relationship()

    log_probability: float

    result_id: int = Field(foreign_key="tokenresult.id")
    result: "TokenResult" = Relationship(back_populates="token_probabilities")


class TokenResult(SQLModel, table=True):
    """Class to store token completion results in DB."""

    id: int | None = Field(default=None, primary_key=True)

    correct_token_id: int = Field(foreign_key="token.id")
    correct_token: Token = Relationship(back_populates="results")

    text_result_id: int = Field(foreign_key="textresult.id")
    text_result: "TextResult" = Relationship(back_populates="token_results")

    token_probabilities: list[TokenProbability] = Relationship(back_populates="result")

    @property
    def k(self) -> int:
        """Number of predicted token possibilities."""
        return len(self.token_probabilities)


class TextResult(SQLModel, table=True):
    """Class to store text completion results in DB."""

    id: int | None = Field(default=None, primary_key=True)
    timestamp: datetime = Field(default_factory=datetime.now)

    sample_id: int = Field(foreign_key="sample.id")
    sample: Sample = Relationship(back_populates="results")

    run_id: int = Field(index=True, foreign_key="run.id")
    run: Run = Relationship(back_populates="results")

    top_1_acc: float
    top_k_acc: float
    k: int

    token_results: list[TokenResult] = Relationship(back_populates="text_result")


def create_db_and_tables(engine: Engine) -> None:
    """Create database and database tables."""
    tables = list(TEXT_COMPLETION_REGISTRY.metadata.tables.values())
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


def get_augmentation(
    session: Session,
    name: str,
    parameter: float | None,
) -> Augmentation | None:
    """Get single augmentation from DB.

    Args:
        session: DB session
        name: name of the augmentation
        parameter: parameter of the augmentation

    Returns:
        one single augmentation or None
    """
    stmt = select(Augmentation).where(
        Augmentation.name == name,
        Augmentation.parameter == parameter,
    )

    results: list[Augmentation] = list(session.exec(stmt))
    return first(results, None)


def get_augmentations(session: Session, name: str | None = None) -> list[Augmentation]:
    """Get augmentations from DB.

    Args:
        session: DB session
        name: name of the augmentation

    Returns:
        all augmentations matching the criteria
    """
    stmt = select(Augmentation)
    if name is not None:
        stmt = stmt.where(Augmentation.name == name)

    result = session.exec(stmt)
    return list(result)


def get_runs(
    session: Session,
    model: Model | None = None,
    dataset: Dataset | None = None,
    augmentation: Augmentation | None = None,
) -> list[Run]:
    """Get an object detection run from DB.

    Args:
        session: DB session
        model: model to select run by
        dataset: dataset to select run by
        augmentation: augmentation to select run by

    Returns:
        list of selected runs
    """
    stmt = select(Run)

    if dataset is not None:
        assert dataset.id is not None
        stmt = stmt.where(Run.dataset_id == dataset.id)

    if model is not None:
        assert model.id is not None
        stmt = stmt.where(Run.model_id == model.id)

    if augmentation is not None:
        assert augmentation.id is not None
        stmt = stmt.where(Run.augmentation_id == augmentation.id)

    return list(session.exec(stmt))


def get_run(
    session: Session, model: Model, dataset: Dataset, augmentation: Augmentation
) -> Run | None:
    """Get an object detection run from DB.

    Args:
        session: DB session
        model: model to select run by
        dataset: dataset to select run by
        augmentation: augmentation to select run by

    Returns:
        the selected run or None
    """
    return first(get_runs(session, model, dataset, augmentation), None)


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


def get_augmentation_by_id(session: Session, id: int) -> Augmentation:
    """Get an augmentation by its id.

    Args:
        session: DB session
        id: id of the augmentation

    Returns:
        the augmentation with the specified id
    """
    return one(session.exec(select(Augmentation).where(Augmentation.id == id)))


def get_sample_by_original_id(session: Session, id: str, dataset: Dataset) -> Sample:
    """Get a sample by its original id.

    Args:
        session: DB session
        dataset: the dataset the sample belongs to
        id: original id (given by the dataset)

    Returns:
        the sample with the specified id
    """
    return one(
        session.exec(
            select(Sample)
            .where(Sample.dataset_id == dataset.id)
            .where(Sample.sample_id == id)
        )
    )


@cache
def get_token_db_id_by_token_str(
    session: Session, model_id: int, token_str: str
) -> int | None:
    """Get the DB id of a token by its string representation.

    Args:
        session: DB session
        model_id: DB model id of the LLM to get the token for
        token_str: string representation of the token

    Returns:
        database id of the token
    """
    token = first(
        session.exec(
            select(Token)
            .where(Token.token_str == token_str)
            .where(Token.model_id == model_id)
        ),
        None,
    )

    if token is not None:
        assert token.id is not None
        return token.id
    else:
        return None


def get_subset_results(
    session: Session, run: Run, subset: Subset | None = None
) -> list[TextResult]:
    """Get all results associated with a subset.

    Args:
        session: DB session
        run: run to search results for
        subset: optional subset to select results for

    Returns:
        results maching the criteria
    """
    stmt = select(TextResult).where(TextResult.run_id == run.id)

    if subset is not None:
        assert subset.id is not None
        subset_sample_ids = select(SampleSubsetLink.sample_id).where(
            SampleSubsetLink.subset_id == subset.id
        )
        stmt = stmt.where(
            TextResult.sample_id.in_(  # type: ignore[attr-defined]
                subset_sample_ids
            )
        )

    return list(session.exec(stmt))


def get_subset_result(
    session: Session, run: Run, subset: Subset
) -> SubsetResult | None:
    """Get the result of a subset.

    Args:
        session: DB session
        run: run to search results for
        subset: optional subset to select results for

    Returns:
        result if any
    """
    assert subset.id is not None
    stmt = select(SubsetResult).where(
        SubsetResult.run_id == run.id, SubsetResult.subset_id == subset.id
    )

    return only(session.exec(stmt))
