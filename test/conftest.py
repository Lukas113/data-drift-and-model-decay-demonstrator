from pathlib import Path

import pytest
from sqlalchemy import Engine
from sqlmodel import create_engine

from ddmd_demonstrator.dataset.object_detection import Coco128Dataset
from ddmd_demonstrator.dataset.text_completion import SwissDialDataset
from ddmd_demonstrator.persistence.object_detection import (
    create_db_and_tables as create_db_and_tables_object_detection,
)
from ddmd_demonstrator.persistence.text_completion import (
    create_db_and_tables as create_db_and_tables_text_completion,
)


@pytest.fixture
def coco128() -> Coco128Dataset:
    return Coco128Dataset(
        root_path=Path("test/data/COCO128val/"),
        annotations_path=Path("test/data/COCO128val/instances_val2017.json"),
    )


@pytest.fixture
def swiss_dial() -> SwissDialDataset:
    return SwissDialDataset("test/data/SwissDial_1.1.json")


@pytest.fixture
def swiss_dial_10() -> SwissDialDataset:
    sd = SwissDialDataset("test/data/SwissDial_1.1.json")
    sd.samples = sd.samples[:10]
    sample_ids = {id for id, _ in sd.samples}

    for _, ids in sd._subsets.items():
        for id in reversed(ids):
            if id not in sample_ids:
                ids.remove(id)

    sd._subsets = {name: ids for name, ids in sd._subsets.items() if ids}

    assert len(sd) == 10
    return sd


@pytest.fixture
def mem_engine_object_detection() -> Engine:
    engine = create_engine("sqlite:///:memory:")
    create_db_and_tables_object_detection(engine)
    return engine


@pytest.fixture
def mem_engine_text_completion() -> Engine:
    engine = create_engine("sqlite:///:memory:")
    create_db_and_tables_text_completion(engine)
    return engine
