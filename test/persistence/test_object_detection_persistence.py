from datetime import datetime

import numpy as np
from sqlalchemy import Engine
from sqlmodel import Session, select

from ddmd_demonstrator.augmentations.image import JPEGAugmentation
from ddmd_demonstrator.dataset.object_detection import Coco128Dataset
from ddmd_demonstrator.persistence.object_detection import (
    Dataset,
    DatasetCategory,
    ImageAugmentation,
    LabelMapper,
    Model,
    ObjectDetectionEvalResult,
    ObjectDetectionRun,
    SampleImage,
    get_datasets,
)


def commit_dataset(dataset: Dataset, session: Session) -> None:
    assert dataset.id is None

    session.add(dataset)
    session.commit()

    session.refresh(dataset)


def test_commit_dataset(mem_engine_object_detection: Engine):
    with Session(mem_engine_object_detection) as sess:
        longname = "foooooooooooo"
        ds = Dataset(shortname="foo", longname=longname)
        commit_dataset(ds, sess)
        assert ds.id is not None

        datasets = get_datasets(sess)
        assert len(datasets) == 1
        assert datasets[0].shortname == "foo"
        assert datasets[0].longname == longname
        assert datasets[0].id is not None


def test_select_all_datasets(mem_engine_object_detection: Engine):
    with Session(mem_engine_object_detection) as sess:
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


def test_select_datasets_by_longname(mem_engine_object_detection: Engine):
    with Session(mem_engine_object_detection) as sess:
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


def test_select_dataset(mem_engine_object_detection: Engine):
    with Session(mem_engine_object_detection) as sess:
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


def test_commit_result(mem_engine_object_detection: Engine):
    with Session(mem_engine_object_detection) as sess:
        ds = Dataset(shortname="coco128", longname="Coco 128 longname")
        model = Model(shortname="yolo", longname="yolo v11 longname")
        aug = ImageAugmentation(
            name="some augmentation", parameter_name="some param", parameter=12.0
        )
        mapper = LabelMapper(name="some-label-mapper")

        sess.add(ds)
        sess.add(model)
        sess.add(aug)
        sess.add(mapper)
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
        assert mapper.id is not None

        db_run = ObjectDetectionRun(
            model_id=model.id,
            dataset_id=ds.id,
            augmentation_id=aug.id,
            label_mapper_id=mapper.id,
        )

        sess.add(db_run)
        sess.commit()
        sess.refresh(db_run)

        assert db_run.id is not None

        res = ObjectDetectionEvalResult(
            image_id="some_random_image",
            run_id=db_run.id,
            category_id=cat.id,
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


def test_augmentation(mem_engine_object_detection: Engine, coco128: Coco128Dataset):
    eval_img, _ = coco128[0]
    with Session(mem_engine_object_detection) as sess:
        augmentation = JPEGAugmentation(20)

        db_aug = ImageAugmentation(
            name=augmentation.get_name(),
            parameter_name=augmentation._parameter_name,
            parameter=augmentation.parameter,
        )

        sess.add(db_aug)
        sess.commit()

        pil_img = eval_img.decode()
        assert np.array_equal(
            np.array(db_aug.apply(pil_img)),
            np.array(augmentation(eval_img).decode()),
        )

        sample_img = SampleImage(
            image_id=eval_img.id, dataset_id=1, content=eval_img.content
        )
        assert np.array_equal(
            np.array(db_aug.apply(sample_img)),
            np.array(augmentation(eval_img).decode()),
        )


def test_delete_dataset(mem_engine_object_detection: Engine) -> None:
    with Session(mem_engine_object_detection) as sess:
        assert not get_datasets(sess), "new database must be empty"

        ds = Dataset(
            longname="longname",
            shortname="shortname",
        )
        sess.add(ds)
        sess.commit()
        sess.refresh(ds)

        assert ds.id is not None

        cat = DatasetCategory(dataset_id=ds.id, code=42, name="Answer")
        model = Model(shortname="yolo", longname="yolo v11 longname")
        aug = ImageAugmentation(
            name="SomeAugmentation", parameter=12, parameter_name="intensity"
        )
        mapper = LabelMapper(name="my-first-label-mapper")
        sess.add(model)
        sess.add(aug)
        sess.add(mapper)
        sess.add(cat)
        sess.commit()

        assert model.id is not None
        assert aug.id is not None
        assert mapper.id is not None

        run = ObjectDetectionRun(
            model_id=model.id,
            dataset_id=ds.id,
            augmentation_id=aug.id,
            label_mapper_id=mapper.id,
        )

        sess.add(run)
        sess.commit()
        assert run.id is not None

        res = ObjectDetectionEvalResult(
            timestamp=datetime(2027, 1, 12, 13, 29),
            image_id="image_id",
            run_id=run.id,
            category_id=cat.id,
            index=0,
            confidence=0.2,
            bbox_x=31.1,
            bbox_y=21.1,
            bbox_w=29.10,
            bbox_h=10.3,
        )
        sess.add(res)
        sess.commit()
