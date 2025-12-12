"""Evaluation for object detection."""

from collections.abc import Iterable
from itertools import chain, product
from multiprocessing import Pool
from typing import Literal, TypedDict, assert_never

import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from more_itertools import one, unzip
from sqlmodel import Session, select
from torch import Tensor
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from ddmd_demonstrator.persistence.object_detection import (
    Dataset as DBDataset,
    ImageAugmentation as DBAugmentation,
    Model as DBModel,
    ObjectDetectionEvalResult as DBResult,
    ObjectDetectionGroundTruth as DBGroundTruth,
    ObjectDetectionRun as DBRun,
    Subset as DBSubset,
    SubsetImage as DBSubsetImage,
    SubsetResult as DBSubsetResult,
    get_augmentations,
    get_dataset_categories,
    get_datasets,
    get_model_categories,
    get_models,
    get_object_detection_runs,
)
from ddmd_demonstrator.utils import assert_not_none, sort_and_groupby


class _DetectionMetricsPred(TypedDict):
    boxes: list[tuple[float, float, float, float]]
    scores: list[float]
    labels: list[int]


class _DetectionMetricsTarget(TypedDict):
    boxes: list[tuple[float, float, float, float]]
    labels: list[int]


class Evaluator:
    """API class to evaluate models.

    The inference results have to already exist in database for the evaluation.
    """

    def __init__(self, session: Session) -> None:
        """Create new evaluator.

        Args:
            session: Database session to use
        """
        super().__init__()
        self.session = session

    def list_models(self, name: str | None = None) -> list[DBModel]:
        """List all available models.

        Args:
            name: name of the model

        Returns:
            list of all models or models matching the name
        """
        return get_models(self.session, name)

    def list_datasets(self, name: str | None = None) -> list[DBDataset]:
        """List all available datasets.

        Args:
            name: name of the dataset

        Returns:
            list of all datasets or datasets matching the name
        """
        return get_datasets(self.session, name)

    def list_augmentations(self, name: str | None = None) -> list[DBAugmentation]:
        """List all available augmentations.

        Args:
            name: name of the augmentation

        Returns:
            list of all augmentations or augmentations matching the name
        """
        return get_augmentations(self.session, name)

    def list_runs(
        self,
        model: DBModel | None = None,
        dataset: DBDataset | None = None,
        augmentation: DBAugmentation | None = None,
    ) -> list[DBRun]:
        """List all available datasets.

        Args:
            dataset: the dataset to select by
            model: the model to select by
            augmentation: the augmentation to select by

        Returns:
            list of all datasets or datasets matching the name
        """
        return get_object_detection_runs(
            self.session, model=model, dataset=dataset, augmentation=augmentation
        )

    def _get_ground_truths_per_image(
        self, dataset: DBDataset, subset: DBSubset | None = None
    ) -> list[_DetectionMetricsTarget]:
        category_code_by_id = {
            cat.id: cat.code for cat in get_dataset_categories(self.session, dataset)
        }
        stmt = select(DBGroundTruth).where(DBGroundTruth.dataset_id == dataset.id)

        if subset is not None:
            assert dataset.id is not None
            assert subset.id is not None
            assert subset.dataset_id == dataset.id
            subset_image_ids = select(DBSubsetImage.image_id).where(
                DBSubsetImage.subset_id == subset.id
            )
            stmt = stmt.where(
                DBGroundTruth.image_id.in_(  # type: ignore[attr-defined]
                    subset_image_ids
                )
            )

        results_by_img: dict[str, list[DBGroundTruth]] = {}
        for res in self.session.exec(stmt):
            if res.image_id not in results_by_img:
                results_by_img[res.image_id] = []

            # only add "real" ground truths and not the ones that mark
            # the absence of detections in an image
            if res.category_id is not None:
                assert res.bbox_x is not None
                assert res.bbox_y is not None
                assert res.bbox_w is not None
                assert res.bbox_h is not None
                assert res.index is not None

                results_by_img[res.image_id].append(res)

        return [
            {
                "boxes": [
                    (
                        assert_not_none(r.bbox_x),
                        assert_not_none(r.bbox_y),
                        assert_not_none(r.bbox_w),
                        assert_not_none(r.bbox_h),
                    )
                    for r in res
                ],
                "labels": ([category_code_by_id[r.category_id] for r in res]),
            }
            for _, res in sorted(results_by_img.items())
        ]

    def _get_results_per_image(
        self,
        run: DBRun,
        subset: DBSubset | None = None,
    ) -> list[_DetectionMetricsPred]:
        assert run.id is not None
        mapper = run.label_mapper.get(run.dataset, run.model)

        category_code_by_id: dict[int, int] = {
            assert_not_none(cat.id): mapped
            for cat in get_model_categories(self.session, run.model)
            if cat.code in mapper and (mapped := mapper[cat.code]) is not None
        }

        stmt = select(DBResult).where(DBResult.run_id == run.id)

        if subset is not None:
            assert subset.id is not None
            assert subset.dataset_id == run.dataset.id
            subset_image_ids = select(DBSubsetImage.image_id).where(
                DBSubsetImage.subset_id == subset.id
            )
            stmt = stmt.where(
                DBResult.image_id.in_(subset_image_ids)  # type: ignore[attr-defined]
            )

        results_by_img: dict[str, list[DBResult]] = {}
        for res in self.session.exec(stmt):
            if res.image_id not in results_by_img:
                results_by_img[res.image_id] = []

            # only add "real" ground truths and not the ones that mark
            # the absence of detections in an image
            if (
                res.category_id is not None
                and res.category_id in category_code_by_id
                and category_code_by_id[res.category_id] is not None
            ):
                assert res.bbox_x is not None
                assert res.bbox_y is not None
                assert res.bbox_w is not None
                assert res.bbox_h is not None
                assert res.index is not None

                results_by_img[res.image_id].append(res)

        return [
            {
                "boxes": (
                    [
                        (
                            assert_not_none(r.bbox_x),
                            assert_not_none(r.bbox_y),
                            assert_not_none(r.bbox_w),
                            assert_not_none(r.bbox_h),
                        )
                        for r in res
                    ]
                ),
                "labels": (
                    [category_code_by_id[assert_not_none(r.category_id)] for r in res]
                ),
                "scores": ([assert_not_none(r.confidence) for r in res]),
            }
            for _, res in sorted(results_by_img.items())
        ]

    def evaluate(
        self,
        run: DBRun,
        subset: DBSubset | None = None,
        *,
        bootstrapping_samples: int = 100,
        force: bool = False,
        verbose: bool = False,
    ) -> None:
        """Evaluate a run.

        The result of the evaluation is stored to database

        Args:
            run: the run to evaluate
            subset: specific subset to evaluate. If the subset is provided, only this
                    subset will be evaluated. Otherwise metrics are calculated on the
                    whole dataset.
            bootstrapping_samples: nuber of bootstrapping iterations
            force: reevaluate already computed results
            verbose: print infos
        """
        if not force and (
            (subset is None and run.map50_mean is not None)
            or (
                subset is not None
                and subset.id in {r.subset_id for r in run.subset_results}
            )
        ):
            return

        if verbose:
            print("evaluating run", run, "subset", subset)

        preds = self._get_results_per_image(run, subset=subset)
        targets = self._get_ground_truths_per_image(run.dataset, subset=subset)

        # bootstrapping
        with Pool() as pool:
            results = list(
                pool.starmap(
                    _bootstrap_eval,
                    zip(
                        [preds] * bootstrapping_samples,
                        [targets] * bootstrapping_samples,
                        range(bootstrapping_samples),
                        strict=True,
                    ),
                )
            )

        map50_mean = float(np.mean(results))
        map50_std = float(np.std(results))

        if subset is None:
            run.map50_mean = map50_mean
            run.map50_std = map50_std

            # commit result to database
            self.session.add(run)
            self.session.commit()
            self.session.refresh(run)

        else:
            assert run.id is not None
            assert subset.id is not None
            subset_res = DBSubsetResult(
                run_id=run.id,
                subset_id=subset.id,
                map50_mean=map50_mean,
                map50_std=map50_std,
            )

            self.session.add(subset_res)
            self.session.commit()
            self.session.refresh(subset_res)
            assert subset_res is not None

    def _check_missing_runs(
        self,
        models: list[DBModel],
        source_dataset_or_subset: DBDataset | DBSubset,
        target_datasets_or_subsets: list[DBDataset | DBSubset],
        augmentations: list[DBAugmentation],
    ) -> None:
        """Helper function to check if inference runs are missing.

        Args:
            models: list of models to check
            source_dataset_or_subset: source dataset (augmentations are only checked
                                      for this one)
            target_datasets_or_subsets: list of datasets to check
            augmentations: list of augmentations to check

        Raises:
            RuntimeError: if any missing inference runs are detected
        """
        missing_runs: set[tuple[str, str, str]] = set()
        identity = one(self.list_augmentations(name="Identity"))

        for model, (dataset_or_subset, augmentation) in product(
            models,
            chain(
                [(ds, identity) for ds in target_datasets_or_subsets],
                [(source_dataset_or_subset, a) for a in augmentations],
            ),
        ):
            dataset = _get_ds(dataset_or_subset)
            runs = self.list_runs(
                model=model, dataset=dataset, augmentation=augmentation
            )

            match runs:
                case []:
                    missing_runs.add(
                        (model.longname, dataset.longname, augmentation.name)
                    )

                case [DBRun() as run]:
                    if isinstance(dataset_or_subset, DBSubset):
                        self.evaluate(run, dataset_or_subset, verbose=True)
                    else:
                        self.evaluate(run, verbose=True)

                case _:
                    msg = "expected run to be unique but found multiple runs"
                    raise RuntimeError(msg)

        if missing_runs:
            msg = "the following inference runs have to be performed:" + "\n".join(
                map(str, missing_runs)
            )
            raise RuntimeError(msg)

    def create_spider_plot(
        self,
        models: list[DBModel],
        source_dataset: DBDataset | DBSubset,
        target_datasets: list[DBDataset | DBSubset],
        augmentations: list[DBAugmentation],
        kind: Literal["decay", "performance"] = "decay",
    ) -> tuple[Figure, Axes]:
        """Create a spider plot to compare the given models.

        Args:
            models: list of models to compare
            source_dataset: reference dataset for model decay
            target_datasets: list of datasets to compare models on
            augmentations: list of augmentations to use for comparison
            kind: kind of plot to produce, can be "decay" or "performance"

        Returns:
            figure and axes objects
        """
        identity = one(self.list_augmentations("Identity"))

        self._check_missing_runs(models, source_dataset, target_datasets, augmentations)

        fig, ax = plt.subplots(subplot_kw={"projection": "polar"})

        dimensions = [*target_datasets, *augmentations]
        angles = np.linspace(0, 2 * np.pi, num=len(dimensions), endpoint=False)

        for model in models:
            if kind == "decay":
                baseline_mean, _std = _get_value(
                    one(
                        self.list_runs(
                            model=model,
                            dataset=_get_ds(source_dataset),
                            augmentation=identity,
                        )
                    ),
                    source_dataset,
                )
            elif kind == "performance":
                baseline_mean = 0
            else:
                assert_never(kind)

            values = [
                _get_value(
                    one(
                        self.list_runs(
                            model=model, dataset=_get_ds(ds), augmentation=aug
                        )
                    ),
                    ds,
                )
                for ds, aug in chain(
                    [(ds, identity) for ds in target_datasets],
                    [(source_dataset, a) for a in augmentations],
                )
            ]
            ax.plot(
                closed(list(angles)),
                closed([1 - (baseline_mean - mean) for mean, _std in values]),
                label=model.longname,
            )

        ax.set_xticks(angles, labels=[_get_label(dim) for dim in dimensions])
        ax.set_yticklabels([])
        ax.legend()

        if kind == "decay":
            ax.set_title("Model Decay")
        elif kind == "performance":
            ax.set_title("Model Performance")
        else:
            assert_never(kind)

        fig.tight_layout()
        return fig, ax

    def create_bar_plot(
        self,
        models: list[DBModel],
        source_dataset: DBDataset | DBSubset,
        target_datasets: list[DBDataset | DBSubset],
        augmentations: list[DBAugmentation],
        kind: Literal["decay", "performance"] = "decay",
    ) -> tuple[Figure, Axes]:
        """Create a bar plot to compare the given models.

        Args:
            models: list of models to compare
            source_dataset: reference dataset for model decay
            target_datasets: list of datasets to compare models on
            augmentations: list of augmentations to use for comparison
            kind: kind of plot to produce, can be "decay" or "performance"

        Returns:
            figure and axes objects
        """
        identity = one(self.list_augmentations("Identity"))

        self._check_missing_runs(models, source_dataset, target_datasets, augmentations)

        fig, ax = plt.subplots()

        dimensions = [*target_datasets, *augmentations]

        positions = np.arange(len(dimensions)) * len(models) * 1.1
        for i, model in enumerate(models):
            if kind == "decay":
                baseline_mean, baseline_std = _get_value(
                    one(
                        self.list_runs(
                            model=model,
                            dataset=_get_ds(source_dataset),
                            augmentation=identity,
                        )
                    ),
                    source_dataset,
                )

            elif kind == "performance":
                baseline_mean = baseline_std = 0

            else:
                assert_never(kind)

            values = [
                _get_value(
                    one(
                        self.list_runs(
                            model=model, dataset=_get_ds(ds), augmentation=aug
                        )
                    ),
                    ds,
                )
                for ds, aug in chain(
                    [(ds, identity) for ds in target_datasets],
                    [(source_dataset, a) for a in augmentations],
                )
            ]

            ax.bar(
                positions + i,
                height=[mean - baseline_mean for mean, _std in values],
                yerr=[max(baseline_std, std) for _mean, std in values],
                error_kw={"capsize": 7},
                width=1,
                label=model.longname,
            )

        ax.plot(
            [positions.min() - 1, positions.max() + len(models)],
            [0, 0],
            color="black",
            linestyle="--",
            linewidth=1,
        )

        ax.legend()
        ax.set_xticks(
            positions + len(models) / 2 - 0.5,
            labels=[_get_label(dim) for dim in dimensions],
            rotation=90,
        )

        if kind == "decay":
            ax.set_ylabel(r"Model Decay ($\Delta$mAP50)")
            ax.set_title("Model Decay")
        elif kind == "performance":
            ax.set_ylabel(r"Model Performance (mAP50)")
            ax.set_title("Model Performance")
        else:
            assert_never(kind)

        fig.tight_layout()
        return fig, ax


def visualize_parameterized(
    evaluation_runs: list[DBRun],
    baseline_runs: list[DBRun] | None = None,
    kind: Literal["decay", "performance"] = "decay",
) -> Iterable[tuple[Figure, Axes]]:
    """Visualize model decay for all augmentations with parameters.

    Args:
        evaluation_runs: runs to use as "decay evaluations"
        baseline_runs: runs to use as baseline. There *must* be at least one per model
        and dataset combination. There *should* be *exactly one* per model and dataset
        combination.
        kind: kind of plot to produce, can be "decay" or "performance"

    Raises:
        ValueError: if baseline_runs is not set and kind is `decay`

    Yields:
        tuples of figure and axes objects, one per (dataset, augmentation) combination.
    """
    parametrized_augmentation_runs = filter(
        lambda run: run.augmentation.parameter is not None, evaluation_runs
    )
    results_by_augmentation_and_dataset = sort_and_groupby(
        parametrized_augmentation_runs,
        key=lambda run: (run.augmentation.name, run.dataset.longname),
    )

    if kind == "decay":
        if baseline_runs is None:
            msg = "baseline_runs must be provided if kind is decay"
            raise ValueError(msg)

        baselines_by_model_name = {
            run.model.longname: run.map50_mean or float("nan") for run in baseline_runs
        }

    elif kind == "performance":
        baselines_by_model_name = {run.model.longname: 0.0 for run in evaluation_runs}

    else:
        assert_never(kind)

    for (aug_name, dataset_name), res in results_by_augmentation_and_dataset.items():
        fig, ax = plt.subplots()
        for name, model_results in sort_and_groupby(
            res, key=lambda run: run.model.longname
        ).items():
            sorted_model_results = sorted(
                model_results,
                key=lambda r: assert_not_none(r.augmentation.parameter),
            )
            ax.plot(
                [
                    r.augmentation.parameter or float("nan")
                    for r in sorted_model_results
                ],
                [
                    (r.map50_mean if r.map50_mean is not None else float("nan"))
                    - (baselines_by_model_name[name])
                    for r in sorted_model_results
                ],
                label=name,
            )
        ax.legend()

        if kind == "decay":
            ax.set_ylabel(r"Model Decay ($\Delta$mAP50)")
            ax.set_title(
                f"Model Decay on Dataset {dataset_name} with {aug_name} Augmentation"
            )
        elif kind == "performance":
            ax.set_ylabel(r"Model Performance (mAP50)")
            ax.set_title(
                f"Model Performance on Dataset {dataset_name} with {
                    aug_name
                } Augmentation"
            )
        else:
            assert_never(kind)

        ax.set_xlabel(one({r.augmentation.parameter_name for r in res}))
        fig.tight_layout()

        yield (fig, ax)


def _get_ds(dataset_or_subset: DBDataset | DBSubset) -> DBDataset:
    match dataset_or_subset:
        case DBDataset() as dataset:
            return dataset
        case DBSubset() as subset:
            return subset.dataset
        case _:
            assert_never(dataset_or_subset)


def _get_label(
    dataset_or_subset_or_augmentation: DBDataset | DBAugmentation | DBSubset,
) -> str:
    match dataset_or_subset_or_augmentation:
        case DBAugmentation() as augmentation:
            return str(augmentation)

        case DBDataset() as dataset:
            return dataset.longname

        case DBSubset() as subset:
            return subset.name

        case _:
            assert_never(dataset_or_subset_or_augmentation)


def _get_value(
    run: DBRun, dataset_or_subset: DBDataset | DBSubset
) -> tuple[float, float]:
    match dataset_or_subset:
        case DBDataset():
            if run.map50_mean is None or run.map50_std is None:
                msg = f"run `{run}` is not yet evaluated"
                raise RuntimeError(msg)

            return run.map50_mean, run.map50_std

        case DBSubset() as subset:
            subset_results_by_run_id: dict[int, tuple[float, float]] = {
                res.subset_id: (res.map50_mean, res.map50_std)
                for res in run.subset_results
            }
            assert subset.id is not None
            return subset_results_by_run_id[subset.id]

        case _:
            assert_never(dataset_or_subset)


def closed[T](it: list[T]) -> list[T]:
    """Convert an "open" list to a "closed" list.

    Returns:
        new list with the first element duplicated to the end
    """
    return [*it, it[0]] if len(it) > 0 else []


def _bootstrap_eval(
    preds: list[_DetectionMetricsPred],
    targets: list[_DetectionMetricsTarget],
    seed: int,
) -> float:
    map_ = MeanAveragePrecision(
        box_format="xywh",
        backend="faster_coco_eval",
    )
    map_.warn_on_many_detections = False

    rng = np.random.default_rng(seed=seed)

    preds_tensor = [
        {
            "boxes": Tensor(p["boxes"]),
            "labels": Tensor(p["labels"]).to(torch.int),
            "scores": Tensor(p["scores"]),
        }
        for p in preds
    ]
    targets_tensor = [
        {"boxes": Tensor(t["boxes"]), "labels": Tensor(t["labels"]).to(torch.int)}
        for t in targets
    ]

    elems = list(zip(preds_tensor, targets_tensor, strict=True))

    assert len(preds) == len(targets)
    preds_sample, targets_sample = unzip(
        rng.choice(
            elems,  # type: ignore[arg-type]
            size=len(preds),
            replace=True,
        )
    )

    metrics = map_.forward(preds=list(preds_sample), target=list(targets_sample))
    result = metrics["map_50"].item()
    assert 0 <= result <= 1.0
    return result
