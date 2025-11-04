from ddmd_demonstrator.persistance import (
    Category,
    Model,
    create_db_and_tables,
    Dataset,
    ObjectDetectionEvalResult,
)
from sqlmodel import create_engine, Session, select
import pytest
from sqlalchemy import Engine


@pytest.fixture
def inmemory_engine() -> Engine:
    engine = create_engine("sqlite:///:memory:")
    create_db_and_tables(engine)
    return engine


def test_commit_dataset(inmemory_engine: Engine):
    with Session(inmemory_engine) as sess:
        foo = Dataset(shortname="foo", longname="foooooooooooo")
        assert foo.id is None

        sess.add(foo)
        sess.commit()

        sess.refresh(foo)

        assert foo.id is not None


def test_select_dataset(inmemory_engine: Engine):
    with Session(inmemory_engine) as sess:
        ds = [
            Dataset(shortname="foo", longname="foooooooooooo"),
            Dataset(shortname="bar", longname="barrrr"),
        ]

        for d in ds:
            sess.add(d)

        sess.commit()

        stmt = select(Dataset)
        selected = sess.exec(stmt)
        for sel, d in zip(selected, ds, strict=True):
            assert sel.shortname == d.shortname
            assert sel.longname == d.longname
            assert sel.id is not None


def test_commit_result(inmemory_engine: Engine):
    with Session(inmemory_engine) as sess:
        ds = Dataset(shortname="coco128", longname="Coco 128 longname")
        model = Model(shortname="yolo", longname="yolo v11 longname")

        sess.add(ds)
        sess.add(model)
        sess.commit()

        sess.refresh(ds)
        sess.refresh(model)

        assert ds.id is not None

        cat = Category(
            name="person",
            dataset_id=ds.id,
            code=42,
        )
        sess.add(cat)
        sess.commit()
        sess.refresh(cat)

        assert ds.id is not None
        assert model.id is not None
        assert cat.id is not None

        res = ObjectDetectionEvalResult(
            image_id="some_random_image",
            model_id=model.id,
            dataset_id=ds.id,
            label=cat.id,
        )

        sess.add(res)
        sess.commit()
        sess.refresh(res)

        assert res.id is not None
