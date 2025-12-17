from sqlalchemy import Engine
from sqlmodel import Session

from ddmd_demonstrator.persistence.text_completion import (
    Dataset,
    Sample,
    SampleSubsetLink,
    Subset,
    get_datasets,
)


def commit_dataset(dataset: Dataset, session: Session) -> None:
    assert dataset.id is None

    session.add(dataset)
    session.commit()

    session.refresh(dataset)


def test_commit_dataset(mem_engine_text_completion: Engine):
    with Session(mem_engine_text_completion) as sess:
        longname = "foooooooooooo"
        ds = Dataset(shortname="foo", longname=longname)
        commit_dataset(ds, sess)
        assert ds.id is not None

        datasets = get_datasets(sess)
        assert len(datasets) == 1
        assert datasets[0].shortname == "foo"
        assert datasets[0].longname == longname
        assert datasets[0].id is not None


def test_commit_subsets_and_samples(mem_engine_text_completion: Engine):
    with Session(mem_engine_text_completion) as sess:
        longname = "foooooooooooo"
        ds = Dataset(shortname="foo", longname=longname)
        commit_dataset(ds, sess)
        assert ds.id is not None

        first_sample_de = Sample(
            dataset_id=ds.id, sample_id="1200_de", text="Der Himmel ist blau."
        )
        first_sample_ch = Sample(
            dataset_id=ds.id, sample_id="1200_ch_ag", text="De Hemmel esch blau."
        )

        second_sample_de = Sample(
            dataset_id=ds.id, sample_id="1201_de", text="Warum ist der Himmel blau?"
        )
        second_sample_ch = Sample(
            dataset_id=ds.id, sample_id="1201_ch_ag", text="Wieso esch de Hemmel blau?"
        )

        sess.add(first_sample_de)
        sess.add(first_sample_ch)
        sess.add(second_sample_de)
        sess.add(second_sample_ch)
        sess.commit()
        sess.refresh(first_sample_de)
        sess.refresh(first_sample_ch)
        sess.refresh(second_sample_de)
        sess.refresh(second_sample_ch)

        assert first_sample_de.id is not None
        assert first_sample_ch.id is not None
        assert second_sample_de.id is not None
        assert second_sample_ch.id is not None

        de_subset = Subset(name="de", dataset_id=ds.id)
        ch_subset = Subset(name="ch", dataset_id=ds.id)

        statement_subset = Subset(name="statement", dataset_id=ds.id)
        question_subset = Subset(name="question", dataset_id=ds.id)

        sess.add(de_subset)
        sess.add(ch_subset)
        sess.add(statement_subset)
        sess.add(question_subset)
        sess.commit()
        sess.refresh(de_subset)
        sess.refresh(ch_subset)
        sess.refresh(statement_subset)
        sess.refresh(question_subset)

        assert de_subset.id is not None
        assert ch_subset.id is not None
        assert statement_subset.id is not None
        assert question_subset.id is not None

        first_link_de = SampleSubsetLink(
            subset_id=de_subset.id, sample_id=first_sample_de.id
        )
        first_link_ch = SampleSubsetLink(
            subset_id=ch_subset.id, sample_id=first_sample_ch.id
        )
        second_link_de = SampleSubsetLink(
            subset_id=de_subset.id, sample_id=second_sample_de.id
        )
        second_link_ch = SampleSubsetLink(
            subset_id=ch_subset.id, sample_id=second_sample_ch.id
        )

        stmt_link_de = SampleSubsetLink(
            subset_id=statement_subset.id, sample_id=first_sample_de.id
        )
        stmt_link_ch = SampleSubsetLink(
            subset_id=statement_subset.id, sample_id=first_sample_ch.id
        )
        quest_link_de = SampleSubsetLink(
            subset_id=question_subset.id, sample_id=second_sample_de.id
        )
        quest_link_ch = SampleSubsetLink(
            subset_id=question_subset.id, sample_id=second_sample_ch.id
        )

        sess.add(first_link_de)
        sess.add(first_link_ch)
        sess.add(second_link_de)
        sess.add(second_link_ch)
        sess.add(stmt_link_de)
        sess.add(stmt_link_ch)
        sess.add(quest_link_de)
        sess.add(quest_link_ch)
        sess.commit()
        sess.refresh(first_link_de)
        sess.refresh(first_link_ch)
        sess.refresh(second_link_de)
        sess.refresh(second_link_ch)
        sess.refresh(stmt_link_de)
        sess.refresh(stmt_link_ch)
        sess.refresh(quest_link_de)
        sess.refresh(quest_link_ch)

        assert ch_subset in first_sample_ch.subsets
        assert statement_subset in first_sample_ch.subsets
        assert de_subset in first_sample_de.subsets
        assert statement_subset in first_sample_de.subsets

        assert first_sample_de in de_subset.samples
        assert first_sample_ch in ch_subset.samples
        assert second_sample_de in de_subset.samples
        assert second_sample_ch in ch_subset.samples

        assert first_sample_de in statement_subset.samples
        assert first_sample_ch in statement_subset.samples
        assert second_sample_de in question_subset.samples
        assert second_sample_ch in question_subset.samples

        assert len(first_sample_ch.subsets) == 2
        assert len(first_sample_de.subsets) == 2
        assert len(question_subset.samples) == 2
        assert len(statement_subset.samples) == 2
