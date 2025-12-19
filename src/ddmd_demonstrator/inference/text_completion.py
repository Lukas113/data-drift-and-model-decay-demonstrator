"""Main evaluation script for text compleation."""

from itertools import product

from sqlmodel import Session, create_engine
from tqdm import tqdm

from ddmd_demonstrator.augmentations.text import (
    Augmentation,
    augmentations as text_augmentations,
)
from ddmd_demonstrator.config.text_completion import TextCompletionConfig
from ddmd_demonstrator.dataset.text_completion import (
    TextCompletionDataset,
    datasets,
)
from ddmd_demonstrator.evaluation.text_completion import Evaluator
from ddmd_demonstrator.persistence.text_completion import (
    Augmentation as DBAugmentation,
    Dataset as DBDataset,
    Model as DBModel,
    Run as DBRun,
    Sample as DBSample,
    SampleSubsetLink,
    Subset as DBSubset,
    TextResult as DBTextResult,
    Token as DBToken,
    TokenProbability as DBTokenProbability,
    TokenResult as DBTokenResult,
    create_db_and_tables,
    get_augmentation,
    get_datasets,
    get_models,
    get_run,
    get_sample_by_original_id,
    get_token_db_id_by_token_str,
)
from ddmd_demonstrator.task.text_completion import (
    Model,
    ModelInfo,
    Token,
    TokenPrediction,
    _ModelProtocol,
)


def _store_general_dataset_information(
    session: Session, dataset: TextCompletionDataset
) -> DBDataset:
    if existing_datasets := get_datasets(session, longname=dataset.longname):
        assert all(ds.shortname == dataset.shortname for ds in existing_datasets), (
            "Dataset with same longname but different shortname already exists"
        )
        db_ds = existing_datasets[0]

    else:
        db_ds = DBDataset(shortname=dataset.shortname, longname=dataset.longname)
        session.add(db_ds)
        session.commit()
        session.refresh(db_ds)

    return db_ds


def _store_samples(
    session: Session,
    dataset: TextCompletionDataset,
    db_dataset: DBDataset,
) -> None:
    assert db_dataset.id is not None

    existing_sample_ids = {sample.sample_id for sample in db_dataset.samples}

    for sample in dataset:
        if sample.id not in existing_sample_ids:
            db_sample = DBSample(
                sample_id=sample.id,
                text=sample.text,
                dataset_id=db_dataset.id,
            )
            session.add(db_sample)

    session.commit()
    session.refresh(db_dataset)


def _store_augmentation_information(
    session: Session, augmentation: Augmentation
) -> DBAugmentation:
    if existing_augmentation := get_augmentation(
        session, augmentation.get_name(), augmentation.parameter
    ):
        return existing_augmentation

    else:
        db_aug = DBAugmentation(
            name=augmentation.get_name(),
            parameter=augmentation.parameter,
            parameter_name=augmentation.parameter_name,
        )
        session.add(db_aug)
        session.commit()
        session.refresh(db_aug)
        return db_aug


def _store_model_information(session: Session, model_info: ModelInfo) -> DBModel:
    if existing_models := get_models(session, longname=model_info.longname):
        assert all(mdl.shortname == model_info.shortname for mdl in existing_models), (
            "Model with same longname but different shortname already exists"
        )
        db_mdl = existing_models[0]

    else:
        db_mdl = DBModel(shortname=model_info.shortname, longname=model_info.longname)
        session.add(db_mdl)
        session.commit()
        session.refresh(db_mdl)

    return db_mdl


def _store_dataset_subset_information(
    session: Session, dataset: TextCompletionDataset, db_dataset: DBDataset
) -> None:
    assert db_dataset.id is not None

    existing_subset_names = {s.name for s in db_dataset.subsets}
    for subset in dataset.get_subsets():
        if subset.name not in existing_subset_names:
            db_subset = DBSubset(
                name=subset.name,
                dataset_id=db_dataset.id,
            )
            session.add(db_subset)
            session.commit()
            session.refresh(db_subset)

            assert db_subset.id is not None

            for sample_id in subset.ids:
                db_sample = get_sample_by_original_id(
                    session=session,
                    id=sample_id,
                    dataset=db_dataset,
                )
                assert db_sample.id is not None
                session.add(
                    SampleSubsetLink(sample_id=db_sample.id, subset_id=db_subset.id)
                )

        session.commit()


def _store_run_information(
    session: Session,
    model: DBModel,
    dataset: DBDataset,
    augmentation: DBAugmentation,
) -> DBRun:
    assert model.id is not None
    assert dataset.id is not None
    assert augmentation.id is not None

    existing_run = get_run(
        session, model=model, dataset=dataset, augmentation=augmentation
    )
    if existing_run is not None:
        return existing_run

    else:
        run = DBRun(
            model_id=model.id,
            dataset_id=dataset.id,
            augmentation_id=augmentation.id,
        )
        session.add(run)
        session.commit()
        session.refresh(run)

        return run


def _store_token(session: Session, db_model: DBModel, token_str: str) -> int:
    existing_token_id = get_token_db_id_by_token_str(
        session,
        token_str=token_str,
        model_id=db_model.id,
    )
    if existing_token_id is not None:
        return existing_token_id
    else:
        assert db_model.id is not None

        token = DBToken(token_str=token_str, model_id=db_model.id)
        session.add(token)
        session.commit()
        session.refresh(token)

        assert token.id is not None
        return token.id


def _evaluate_prediction(
    pred: list[TokenPrediction],
    true: list[Token],
) -> tuple[float, float, int]:
    top_1_cnt = 0
    top_k_cnt = 0
    k = None

    for tr, gt in zip(pred[1:], true[1:], strict=True):
        if k is None:
            k = len(tr.predictions)
        else:
            assert (
                1 < len(tr.predictions) <= k
            ), f"expected more than 1 and less than or equal to {k} tokens but found {
                len(tr.predictions)
            }"

        if gt.token_str in tr.predictions:
            top_k_cnt += 1

            p = tr.predictions[gt.token_str]
            if p == max(tr.predictions.values()):
                top_1_cnt += 1

    assert k is not None

    return (top_1_cnt / len(pred), top_k_cnt / len(pred), k)


def _store_text_results(
    session: Session,
    db_model: DBModel,
    db_dataset: DBDataset,
    token_predictions: list[TokenPrediction],
    *,
    ground_truth_tokens: list[Token],
    sample_id: str,
    run: DBRun,
) -> None:
    assert run.id is not None

    sample = get_sample_by_original_id(session, dataset=db_dataset, id=sample_id)
    assert sample.id is not None

    top_1_acc, top_k_acc, k = _evaluate_prediction(
        token_predictions, ground_truth_tokens
    )
    db_text_result = DBTextResult(
        sample_id=sample.id,
        run_id=run.id,
        top_1_acc=top_1_acc,
        top_k_acc=top_k_acc,
        k=k,
    )
    session.add(db_text_result)
    session.commit()
    session.refresh(db_text_result)

    assert db_text_result.id is not None

    for res, gt in zip(token_predictions, ground_truth_tokens, strict=True):
        db_res = DBTokenResult(
            text_result_id=db_text_result.id,
            correct_token_id=_store_token(
                session,
                db_model,
                gt.token_str,
            ),
        )

        session.add(db_res)
        session.commit()
        session.refresh(db_res)

        assert db_res.id is not None

        for token_str, proba in res.predictions.items():
            db_token_proba = DBTokenProbability(
                token_id=_store_token(session, db_model, token_str),
                log_probability=proba,
                result_id=db_res.id,
            )
            session.add(db_token_proba)

        session.commit()


def _run_inference_single_augmentation(
    session: Session,
    dataset: TextCompletionDataset,
    augmentation: Augmentation,
    model: _ModelProtocol,
    k: int,
) -> None:
    """Evaluate the model on the dataset."""
    db_ds = _store_general_dataset_information(session, dataset)
    _store_samples(session, dataset, db_ds)
    _store_dataset_subset_information(session, dataset, db_ds)

    db_augment = _store_augmentation_information(session, augmentation)
    db_model = _store_model_information(session, model.get_modelinfo())
    db_run = _store_run_information(session, db_model, db_ds, db_augment)

    assert db_ds.id is not None
    assert db_model.id is not None

    existing_sample_ids = {r.sample.sample_id for r in db_run.results}

    for sample in tqdm(dataset):
        if sample.id in existing_sample_ids:
            continue

        tokens = model.tokenize(sample.text)

        acc: list[str] = [tokens[0].token_str]
        results: list[TokenPrediction] = [TokenPrediction(predictions={})]
        for t in tokens[1:]:
            prompt = "".join(acc)
            acc.append(t.token_str)

            results.append(model.predict_next_token(prompt, k))

        _store_text_results(
            session,
            db_model,
            db_ds,
            token_predictions=results,
            sample_id=sample.id,
            run=db_run,
            ground_truth_tokens=tokens,
        )


def run_inference(config: TextCompletionConfig) -> None:
    """Run text completion inference on all models and datasets.

    Raises:
        RuntimeError: if models, datasets or augmentations specified in the config
                      can not be found
    """
    # check datasets are available
    for dataset_name in config.inference_config.datasets:
        if dataset_name not in datasets:
            msg = f"Dataset `{dataset_name}` could not be found in dataset registry"
            raise RuntimeError(msg)

    # check models are available
    for model_cfg in config.inference_config.model_configs:
        try:
            Model(url=model_cfg.url, model=model_cfg.model).get_modelinfo()

        except Exception as ex:
            msg = " ".join(
                [
                    f"Error requesting model info from model at `{model_cfg.url}`.",
                    "Make sure the model base url is correct and the server is running",
                ]
            )
            raise RuntimeError(msg) from ex

    # check augmentations are available
    for aug_cfg in config.inference_config.augmentation_configs:
        if aug_cfg.name not in text_augmentations:
            msg = f"Augmentation `{
                aug_cfg.name
            }` could not be found in text augmentations registry"
            raise RuntimeError(msg)

    engine = create_engine("sqlite:///text_completion_database.db")
    create_db_and_tables(engine)
    with Session(engine) as session:
        aug_cfgs: list[tuple[str, float | None]] = [
            (cfg.name, param)
            for cfg in config.inference_config.augmentation_configs
            for param in ([None] if cfg.parameter is None else cfg.parameter)
        ]
        for model_cfg, dataset_name, (
            augmentation_name,
            augmentation_parameter,
        ) in tqdm(
            product(
                config.inference_config.model_configs,
                config.inference_config.datasets,
                aug_cfgs,
            ),
            desc="Inference Overall Progress:",
            position=1,
            total=len(config.inference_config.model_configs)
            * len(config.inference_config.datasets)
            * len(aug_cfgs),
        ):
            model = Model(url=model_cfg.url, model=model_cfg.model)
            dataset_init_args = config.dataset_configs[dataset_name]
            dataset = datasets[dataset_name](**dataset_init_args)
            assert isinstance(dataset, TextCompletionDataset), (
                "dataset must be an TextCompletionDataset"
            )
            augmentation = text_augmentations[augmentation_name](augmentation_parameter)

            _run_inference_single_augmentation(
                session,
                dataset,
                augmentation,
                model,
                cfg.inference_config.k,
            )

        # evaluate runs
        e = Evaluator(session)
        for run in tqdm(e.list_runs(), desc="Evaluation"):
            try:
                e.evaluate(run)

                # evaluate subsets
                for sub in run.dataset.subsets:
                    e.evaluate(run, sub)

            except Exception as ex:
                print(ex)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(
        description="Interference script for ddmd demonstrator (text completion)"
    )
    parser.add_argument("--config", help="configuration file to use")

    args = parser.parse_args()

    cfg = TextCompletionConfig.load(args.config)
    run_inference(cfg)
