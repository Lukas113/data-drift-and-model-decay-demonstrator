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
def mem_engine_object_detection() -> Engine:
    engine = create_engine("sqlite:///:memory:")
    create_db_and_tables_object_detection(engine)
    return engine


@pytest.fixture
def mem_engine_text_completion() -> Engine:
    engine = create_engine("sqlite:///:memory:")
    create_db_and_tables_text_completion(engine)
    return engine
