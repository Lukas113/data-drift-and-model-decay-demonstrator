from pathlib import Path

import pytest
from sqlalchemy import Engine
from sqlmodel import create_engine

from ddmd_demonstrator.dataset import Coco128Dataset
from ddmd_demonstrator.persistance import (
    create_db_and_tables,
)


@pytest.fixture
def coco128() -> Coco128Dataset:
    return Coco128Dataset(
        root_path=Path("test/data/COCO128val/"),
        annotations_path=Path("test/data/COCO128val/instances_val2017.json"),
    )


@pytest.fixture
def mem_engine() -> Engine:
    engine = create_engine("sqlite:///:memory:")
    create_db_and_tables(engine)
    return engine
