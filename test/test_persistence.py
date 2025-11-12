import pytest
from sqlalchemy import Engine
from sqlmodel import Session, create_engine, select

from ddmd_demonstrator.persistance import (
    Dataset,
    DatasetCategory,
    ImageAugmentation,
    Model,
    ObjectDetectionEvalResult,
    ObjectDetectionRun,
    create_db_and_tables,
    get_datasets,
)


@pytest.fixture
def inmemory_engine() -> Engine:
    engine = create_engine("sqlite:///:memory:")
    create_db_and_tables(engine)
    return engine


def commit_dataset(dataset: Dataset, session: Session) -> None:
    assert dataset.id is None

    session.add(dataset)
    session.commit()

    session.refresh(dataset)


def test_commit_dataset(inmemory_engine: Engine):
    with Session(inmemory_engine) as sess:
        longname = "foooooooooooo"
        ds = Dataset(shortname="foo", longname=longname)
        commit_dataset(ds, sess)
        assert ds.id is not None

        datasets = get_datasets(sess)
        assert len(datasets) == 1
        assert datasets[0].shortname == "foo"
        assert datasets[0].longname == longname
        assert datasets[0].id is not None


def test_select_all_datasets(inmemory_engine: Engine):
    with Session(inmemory_engine) as sess:
        longname = "foooooooooooo"
        first = Dataset(shortname="foo", longname=longname)
        commit_dataset(first, sess)

        res = get_datasets(sess)
        assert isinstance(res, list)
        assert len(res) == 1
        assert res[0].longname == longname

        second = Dataset(shortname="second", longname="second_longname")
        commit_dataset(second, sess)

        res = get_datasets(sess)
        assert isinstance(res, list)
        assert len(res) == 2


def test_select_datasets_by_longname(inmemory_engine: Engine):
    with Session(inmemory_engine) as sess:
        fst_longname = "first_longname"
        first = Dataset(shortname="foo", longname=fst_longname)
        snd_longname = "second_longname"
        second = Dataset(shortname="second", longname=snd_longname)
        commit_dataset(first, sess)
        commit_dataset(second, sess)

        res = get_datasets(sess, longname=snd_longname)
        assert isinstance(res, list)
        assert len(res) == 1
        assert res[0].longname == snd_longname
        assert res[0].shortname == "second"

        res = get_datasets(sess, longname=fst_longname)
        assert isinstance(res, list)
        assert len(res) == 1
        assert res[0].longname == fst_longname
        assert res[0].shortname == "foo"

        res = get_datasets(sess, longname="no_such_name")
        assert isinstance(res, list)
        assert len(res) == 0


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
        aug = ImageAugmentation(name="some augmentation", strength=12.0)

        sess.add(ds)
        sess.add(model)
        sess.add(aug)
        sess.commit()

        sess.refresh(ds)
        sess.refresh(model)

        assert ds.id is not None

        cat = DatasetCategory(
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
        assert aug.id is not None

        db_run = ObjectDetectionRun(
            model_id=model.id, dataset_id=ds.id, augmentation_id=aug.id
        )

        sess.add(db_run)
        sess.commit()
        sess.refresh(db_run)

        assert db_run.id is not None

        res = ObjectDetectionEvalResult(
            image_id="some_random_image",
            run_id=db_run.id,
            label=cat.id,
            confidence=0.7,
            index=1,
            bbox_x=1,
            bbox_y=2,
            bbox_w=3,
            bbox_h=4,
        )

        sess.add(res)
        sess.commit()
        sess.refresh(res)

        assert res.id is not None
