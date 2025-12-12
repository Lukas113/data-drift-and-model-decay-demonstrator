import pytest

from ddmd_demonstrator.label_mapping import (
    EmptyIntersectionError,
    LabelsNotIdenticalError,
    create_identical_name_mapping,
    create_subset_mapping,
)
from ddmd_demonstrator.persistence.object_detection import (
    Dataset as DBDataset,
    DatasetCategory as DBDatasetCategory,
    Model as DBModel,
    ModelCategory as DBModelCategory,
)


@pytest.mark.parametrize(
    ("ds_cats", "model_cats", "expected"),
    [
        ({}, {}, {}),
        ({3: "foo"}, {42: "foo"}, {42: 3}),
        ({3: "foo", 17: "bar"}, {42: "foo", 1: "bar"}, {42: 3, 1: 17}),
    ],
)
def test_identical_name_mapping(
    ds_cats: dict[int, str], model_cats: dict[int, str], expected: dict[int, int]
) -> None:
    dataset = DBDataset(shortname="dbshort", longname="dblong")
    dataset.categories = [
        DBDatasetCategory(dataset_id=1, code=code, name=name)
        for code, name in ds_cats.items()
    ]

    model = DBModel(shortname="modelshort", longname="modellong")
    model.categories = [
        DBModelCategory(model_id=1, code=code, name=name)
        for code, name in model_cats.items()
    ]

    mapping = create_identical_name_mapping(dataset, model)

    assert mapping == expected


@pytest.mark.parametrize(
    ("ds_cats", "model_cats"),
    [
        ({3: "foo"}, {}),
        ({}, {42: "bar"}),
        ({3: "foo"}, {42: "bar"}),
        ({3: "foo", 17: "baz"}, {42: "foo", 1: "bar"}),
    ],
)
def test_identical_name_mapping_fails(
    ds_cats: dict[int, str], model_cats: dict[int, str]
) -> None:
    dataset = DBDataset(shortname="dbshort", longname="dblong")
    dataset.categories = [
        DBDatasetCategory(dataset_id=1, code=code, name=name)
        for code, name in ds_cats.items()
    ]

    model = DBModel(shortname="modelshort", longname="modellong")
    model.categories = [
        DBModelCategory(model_id=1, code=code, name=name)
        for code, name in model_cats.items()
    ]

    with pytest.raises(LabelsNotIdenticalError):
        create_identical_name_mapping(dataset, model)


@pytest.mark.parametrize(
    ("ds_cats", "model_cats", "expected"),
    [
        ({}, {}, {}),
        ({3: "foo"}, {42: "foo"}, {42: 3}),
        ({3: "foo", 17: "bar"}, {42: "foo", 1: "bar"}, {42: 3, 1: 17}),
        ({3: "foo", 17: "baz"}, {42: "foo", 1: "bar"}, {42: 3}),
    ],
)
def test_identical_name_subset_mapping(
    ds_cats: dict[int, str], model_cats: dict[int, str], expected: dict[int, int]
) -> None:
    dataset = DBDataset(shortname="dbshort", longname="dblong")
    dataset.categories = [
        DBDatasetCategory(dataset_id=1, code=code, name=name)
        for code, name in ds_cats.items()
    ]

    model = DBModel(shortname="modelshort", longname="modellong")
    model.categories = [
        DBModelCategory(model_id=1, code=code, name=name)
        for code, name in model_cats.items()
    ]

    mapping = create_subset_mapping(dataset, model)

    assert mapping == expected


@pytest.mark.parametrize(
    ("ds_cats", "model_cats"),
    [
        ({3: "foo"}, {3: "bar"}),
        ({31: "foo"}, {12: "bar"}),
        ({3: "fooo", 17: "baz"}, {42: "foo", 1: "bar"}),
    ],
)
def test_identical_name_subset_mapping_fails(
    ds_cats: dict[int, str], model_cats: dict[int, str]
) -> None:
    dataset = DBDataset(shortname="dbshort", longname="dblong")
    dataset.categories = [
        DBDatasetCategory(dataset_id=1, code=code, name=name)
        for code, name in ds_cats.items()
    ]

    model = DBModel(shortname="modelshort", longname="modellong")
    model.categories = [
        DBModelCategory(model_id=1, code=code, name=name)
        for code, name in model_cats.items()
    ]

    with pytest.raises(EmptyIntersectionError):
        create_subset_mapping(dataset, model)
