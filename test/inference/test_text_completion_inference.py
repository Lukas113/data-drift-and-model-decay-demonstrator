from more_itertools import one
from sqlalchemy import Engine
from sqlmodel import Session

from ddmd_demonstrator.augmentations.text import IdentityAugmentation
from ddmd_demonstrator.dataset.text_completion import TextCompletionDataset
from ddmd_demonstrator.evaluation.text_completion import Evaluator
from ddmd_demonstrator.inference.text_completion import (
    _run_inference_single_augmentation,
    _store_samples,
)
from ddmd_demonstrator.persistence.text_completion import (
    Dataset as DBDataset,
    get_datasets,
    get_runs,
    get_sample_by_original_id,
)
from ddmd_demonstrator.task.text_completion import ModelInfo, Token, TokenPrediction


class DummyModel:
    def get_modelinfo(self) -> ModelInfo:
        return ModelInfo(longname="dummy model", shortname="dummy")

    def tokenize(self, text: str) -> list[Token]:
        return [self.detokenize(ord(c)) for c in text]

    def detokenize(self, token: int) -> Token:
        return Token(token=token, token_str=chr(token))

    def predict_next_token(self, text: str, k: int) -> TokenPrediction:  # noqa: ARG002
        return TokenPrediction(
            predictions={"e": 17.4, "n": 9.78, "i": 7.55, "s": 7.27, "r": 7.00}
        )


def test_store_samples(
    mem_engine_text_completion: Engine,
    swiss_dial_10: TextCompletionDataset,
) -> None:
    with Session(mem_engine_text_completion) as sess:
        assert not get_datasets(sess), "new database must not contain any runs"
        db_ds = DBDataset(shortname="swissdial10", longname="Swiss Dialects 10")
        sess.add(db_ds)
        sess.commit()
        sess.refresh(db_ds)

        assert len(db_ds.samples) == 0

        _store_samples(sess, swiss_dial_10, db_ds)

        sess.refresh(db_ds)
        assert len(db_ds.samples) == 10

        for sample in swiss_dial_10:
            assert get_sample_by_original_id(sess, sample.id, db_ds)


def test_run_single_augmentation(
    mem_engine_text_completion: Engine,
    swiss_dial_10: TextCompletionDataset,
) -> None:
    identity = IdentityAugmentation(None)
    model = DummyModel()
    with Session(mem_engine_text_completion) as sess:
        assert not get_runs(sess), "new database must not contain any runs"
        _run_inference_single_augmentation(
            sess,
            dataset=swiss_dial_10,
            augmentation=identity,
            model=model,
            k=3,
        )
        db_ds: DBDataset = one(get_datasets(session=sess))
        assert len(db_ds.samples) == len(swiss_dial_10)

        run = one(get_runs(sess))

        assert len(run.results) == len(swiss_dial_10)
        for res in run.results:
            assert 0 < res.top_1_acc < 1
            assert 0 < res.top_k_acc < 1


def test_eval(
    mem_engine_text_completion: Engine,
    swiss_dial_10: TextCompletionDataset,
) -> None:
    identity = IdentityAugmentation(None)
    model = DummyModel()
    with Session(mem_engine_text_completion) as sess:
        assert not get_runs(sess), "new database must not contain any runs"
        _run_inference_single_augmentation(
            sess,
            dataset=swiss_dial_10,
            augmentation=identity,
            model=model,
            k=7,
        )
        run = one(get_runs(sess))

        assert run.top_1_acc_mean is None
        assert run.top_k_acc_mean is None

        e = Evaluator(sess)
        e.evaluate(run)

        assert run.top_1_acc_mean is not None
        assert run.top_k_acc_mean is not None

        assert 0 < run.top_1_acc_mean < 1
        assert 0 < run.top_k_acc_mean < 1
