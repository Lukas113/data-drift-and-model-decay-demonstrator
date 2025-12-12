"""Label mapping functions.

Label mapping functions must return a mapping from model codes to dataset (ground truth)
codes. If a model category has no equivalence in the dataset the value of the mapping
should be `None`. To exclude a model category, omit its key in the mapping.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Final, Protocol

from ddmd_demonstrator.config.object_detection import CategoryMapperConfig
from ddmd_demonstrator.registry import Registry


class _CategoryProto(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def code(self) -> int: ...


class _HasCategories(Protocol):
    @property
    def categories(self) -> Sequence[_CategoryProto]: ...


mappers: Final[
    Registry[Callable[[_HasCategories, _HasCategories], Mapping[int, int | None]]]
] = Registry()


class LabelsNotIdenticalError(RuntimeError):
    """Exception for non identical category names."""


class EmptyIntersectionError(RuntimeError):
    """Exception for empty intersection between label categories."""


@mappers.register("identical_name")
def create_identical_name_mapping(
    dataset: _HasCategories,
    model: _HasCategories,
) -> dict[int, int | None]:
    """Create a mapping between model categories and dataset categories.

    This function creates a simple mapping by mapping the categories based on the
    name.

    Args:
        dataset: dataset to get the categories from
        model: model to get the categories from

    Raises:
        LabelsNotIdenticalError: if names in both datasets are not identical

    Returns:
        dictionary mapping model labels to dataset labels
    """
    model_category_ids_by_name = {cat.name: cat.code for cat in model.categories}
    dataset_category_ids_by_name = {cat.name: cat.code for cat in dataset.categories}

    if set(model_category_ids_by_name.keys()) != set(
        dataset_category_ids_by_name.keys()
    ):
        msg = "labels of dataset and model are not identical"
        raise LabelsNotIdenticalError(msg)

    return {
        model_category_ids_by_name[name]: dataset_category_ids_by_name[name]
        for name in model_category_ids_by_name
    }


@mappers.register("identical_name_subset")
def create_subset_mapping(
    dataset: _HasCategories, model: _HasCategories
) -> dict[int, int | None]:
    """Create a mapping between model categories and dataset categories.

    This function creates a simple mapping by mapping the categories based on the
    name. Only categories present in model and dataset are mapped.

    Args:
        dataset: dataset to get the categories from
        model: model to get the categories from

    Raises:
        EmptyIntersectionError: in case no intersection was found between model classes
                                and dataset classes

    Returns:
        dictionary mapping model labels to dataset labels
    """
    model_category_ids_by_name = {cat.name: cat.code for cat in model.categories}
    dataset_category_ids_by_name = {cat.name: cat.code for cat in dataset.categories}

    mapping = {
        model_category_ids_by_name[name]: dataset_category_ids_by_name.get(name)
        for name in model_category_ids_by_name
        if name in dataset_category_ids_by_name
    }

    if model_category_ids_by_name and dataset_category_ids_by_name and not mapping:
        msg = "intersection between model categories and dataset categories was empty"
        raise EmptyIntersectionError(msg)

    return mapping


def get_mapper_name(
    dataset_name: str,
    model_name: str,
    mapper_cfgs: list[CategoryMapperConfig],
) -> str:
    """Get the configured mapping function.

    Args:
        dataset_name: longname of the dataset
        model_name: longname of the model
        mapper_cfgs: mapper configuration

    Raises:
        RuntimeError: if no mapping was found

    Returns:
        function creating a mapping from dataset and model
    """
    for cfg in mapper_cfgs:
        if re.match(cfg.dataset_matches, dataset_name) and re.match(
            cfg.model_matches, model_name
        ):
            return cfg.mapper_name

    msg = (
        f"no label mapping found for model `{model_name}` and dataset `{dataset_name}`"
    )
    raise RuntimeError(msg)
