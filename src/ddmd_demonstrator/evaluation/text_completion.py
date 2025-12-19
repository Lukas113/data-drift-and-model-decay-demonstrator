"""Evaluation for text completion."""

from collections.abc import Iterable
from itertools import chain, product
from typing import Literal, TypeAlias, assert_never, cast

import numpy as np
from htpy import Element, div, span, table, td, th, tr
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import Colormap
from matplotlib.figure import Figure
from more_itertools import one
from sqlmodel import Session

from ddmd_demonstrator.persistence.text_completion import (
    Augmentation as DBAugmentation,
    Dataset as DBDataset,
    Model as DBModel,
    Run as DBRun,
    Subset as DBSubset,
    SubsetResult as DBSubsetResult,
    TextResult as DBTextResult,
    Token as DBToken,
    get_augmentations,
    get_datasets,
    get_models,
    get_runs,
    get_subset_result,
    get_subset_results,
)
from ddmd_demonstrator.utils import assert_not_none, sort_and_groupby

TextCompletionMetricsType: TypeAlias = Literal["top_1_acc", "top_k_acc"]  # noqa: UP040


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
        return get_runs(
            self.session, model=model, dataset=dataset, augmentation=augmentation
        )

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
            (
                subset is None
                and run.top_1_acc_mean is not None
                and run.top_1_acc_std is not None
                and run.top_k_acc_mean is not None
                and run.top_k_acc_std is not None
            )
            or (
                subset is not None
                and subset.id in {r.subset_id for r in run.subset_results}
            )
        ):
            return

        if verbose:
            print("evaluating run", run, "subset", subset)

        data = np.array(
            [
                (res.top_1_acc, res.top_k_acc, len(res.token_results))
                for res in get_subset_results(self.session, run=run, subset=subset)
            ],
            dtype=np.float64,
        )

        # bootstrapping
        rng = np.random.default_rng()
        acc = data[:, :2]
        w = data[:, 2]
        idx = rng.integers(
            low=0,
            high=data.shape[0],
            size=(data.shape[0], bootstrapping_samples),
        )
        samples = acc[idx]
        weights = np.repeat(np.expand_dims(w[idx], axis=2), 2, axis=2)
        bootstrapped_acc = np.average(samples, axis=0, weights=weights)
        top_1_acc_mean, top_k_acc_mean = np.average(bootstrapped_acc, axis=0)
        top_1_acc_std, top_k_acc_std = np.std(bootstrapped_acc, axis=0)

        values, counts = np.unique([res.k for res in run.results], return_counts=True)
        k = values[np.argmax(counts)]

        if subset is None:
            run.top_1_acc_mean = top_1_acc_mean
            run.top_1_acc_std = top_1_acc_std
            run.top_k_acc_mean = top_k_acc_mean
            run.top_k_acc_std = top_k_acc_std
            run.k = k

            # commit result to database
            self.session.add(run)
            self.session.commit()
            self.session.refresh(run)

        else:
            assert run.id is not None
            assert subset.id is not None

            existing_result = get_subset_result(self.session, run, subset=subset)
            if existing_result is None:
                subset_res = DBSubsetResult(
                    run_id=run.id,
                    subset_id=subset.id,
                    top_1_acc_mean=top_1_acc_mean,
                    top_1_acc_std=top_1_acc_std,
                    top_k_acc_mean=top_k_acc_mean,
                    top_k_acc_std=top_k_acc_std,
                    k=k,
                )
                self.session.add(subset_res)
                self.session.commit()
                self.session.refresh(subset_res)
                assert subset_res is not None

            else:
                existing_result.top_1_acc_mean = top_1_acc_mean
                existing_result.top_1_acc_std = top_1_acc_std
                existing_result.top_k_acc_mean = top_k_acc_mean
                existing_result.top_k_acc_std = top_k_acc_std
                existing_result.k = k

                self.session.add(existing_result)
                self.session.commit()
                self.session.refresh(existing_result)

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
        metric: TextCompletionMetricsType = "top_1_acc",
    ) -> tuple[Figure, Axes]:
        """Create a spider plot to compare the given models.

        Args:
            models: list of models to compare
            source_dataset: reference dataset for model decay
            target_datasets: list of datasets to compare models on
            augmentations: list of augmentations to use for comparison
            kind: kind of plot to produce, can be "decay" or "performance"
            metric: metric to use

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
                    metric,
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
                    metric=metric,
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
        metric: TextCompletionMetricsType = "top_1_acc",
    ) -> tuple[Figure, Axes]:
        """Create a bar plot to compare the given models.

        Args:
            models: list of models to compare
            source_dataset: reference dataset for model decay
            target_datasets: list of datasets to compare models on
            augmentations: list of augmentations to use for comparison
            kind: kind of plot to produce, can be "decay" or "performance"
            metric: metric to use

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
                    metric,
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
                    metric,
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
            ax.set_ylabel(rf"Model Decay ($\Delta${metric})")
            ax.set_title("Model Decay")
        elif kind == "performance":
            ax.set_ylabel(f"Model Performance ({metric})")
            ax.set_title("Model Performance")
        else:
            assert_never(kind)

        fig.tight_layout()
        return fig, ax


def visualize_parameterized(
    evaluation_runs: list[DBRun],
    baseline_runs: list[DBRun] | None = None,
    kind: Literal["decay", "performance"] = "decay",
    metric: TextCompletionMetricsType = "top_1_acc",
) -> Iterable[tuple[Figure, Axes]]:
    """Visualize model decay for all augmentations with parameters.

    Args:
        evaluation_runs: runs to use as "decay evaluations"
        baseline_runs: runs to use as baseline. There *must* be at least one per model
        and dataset combination. There *should* be *exactly one* per model and dataset
        combination.
        kind: kind of plot to produce, can be "decay" or "performance"
        metric: metric to use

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
            run.model.longname: run.top_1_acc_mean or float("nan")
            for run in baseline_runs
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
                    (r.top_1_acc_mean if r.top_1_acc_mean is not None else float("nan"))
                    - (baselines_by_model_name[name])
                    for r in sorted_model_results
                ],
                label=name,
            )
        ax.legend()

        if kind == "decay":
            ax.set_ylabel(rf"Model Decay ($\Delta${metric})")
            ax.set_title(
                f"Model Decay on Dataset {dataset_name} with {aug_name} Augmentation"
            )
        elif kind == "performance":
            ax.set_ylabel(f"Model Performance ({metric})")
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
    run: DBRun,
    dataset_or_subset: DBDataset | DBSubset,
    metric: TextCompletionMetricsType,
) -> tuple[float, float]:
    def get_metric(
        run_or_subsetresult: DBRun | DBSubsetResult,
        metric: TextCompletionMetricsType,
    ) -> tuple[float, float]:
        result: tuple[float | None, float | None]
        match metric:
            case "top_1_acc":
                result = (
                    run_or_subsetresult.top_1_acc_mean,
                    run_or_subsetresult.top_1_acc_std,
                )
            case "top_k_acc":
                result = (
                    run_or_subsetresult.top_k_acc_mean,
                    run_or_subsetresult.top_k_acc_std,
                )
            case _:
                assert_never(metric)

        if any(r is None for r in result):
            msg = f"run `{run}` is not yet evaluated"
            raise RuntimeError(msg)

        # type narrowing does not work right in this case, the above exception would be
        # raised if any of the tuple elements were None
        return cast("tuple[float, float]", result)

    match dataset_or_subset:
        case DBDataset():
            value = get_metric(run, metric)
            return value

        case DBSubset() as subset:
            value = get_metric(
                one(sr for sr in run.subset_results if sr.subset_id == subset.id),
                metric,
            )
            return value

        case _:
            assert_never()


def closed[T](it: list[T]) -> list[T]:
    """Convert an "open" list to a "closed" list.

    Returns:
        new list with the first element duplicated to the end
    """
    return [*it, it[0]] if len(it) > 0 else []


def _color_to_html(
    color: tuple[np.float64, np.float64, np.float64, np.float64]
    | tuple[
        float,
        float,
        float,
        float,
    ],
) -> str:
    return "#" + "".join([f"{round(channel * 255):02x}" for channel in color])


def _visualize_whitespace(s: str) -> str:
    substitutions = {
        "\n": "↩",
        "\r": "↩",
        " ": "␣",
        "\t": "⇥",
    }
    return "".join([substitutions.get(c, c) for c in s])


def _style_pred(
    preds: tuple[float, DBToken],
    true: str,
    colorbars: tuple[Colormap, Colormap],
) -> Element:
    log_proba, token = preds

    proba = np.exp(log_proba)
    assert 0 <= proba <= 1
    assert isinstance(proba, float)

    is_correct = true == token.token_str
    cm = colorbars[is_correct]
    bg = _color_to_html(cm(proba))
    fg = "white" if proba > 0.7 else "black"
    border_style = (
        f"2px solid {_color_to_html(cm(0.7))}" if is_correct else "transparent"
    )
    style = f"background: {bg}; color: {fg}; border: {border_style}"
    tooltip = f"{('✅' if is_correct else '❌')} p={proba:.2g}"

    return td(style=style, title=tooltip)[_visualize_whitespace(token.token_str)]


def _create_colorbars(colormaps: tuple[Colormap, Colormap]) -> Element:
    bars: list[Element] = []
    for cm, kind in zip(colormaps, ["Incorrect", "Correct"], strict=True):
        colors = ", ".join(
            [_color_to_html(col) for col in cm(np.linspace(0, 1, num=5))]
        )
        gradient = f"linear-gradient(to right, {colors})"
        bars.append(
            div[
                span(style="font-weight: bold;")[f"{kind} Predictions:"],
                div(style="display: flex")[
                    div(style="font-weight: bold;")["0.0"],
                    div(
                        style=";".join(
                            [
                                "width: 50ex",
                                "height: 20px",
                                f"background-image: {gradient}",
                                "margin: 5px",
                            ]
                        )
                    ),
                    div(style="font-weight: bold")["1.0"],
                ],
            ]
        )
    return div[bars]


def _get_colormap(key: str) -> Colormap:
    return assert_not_none(plt.colormaps.get(key))


def render_prediction_result(result: DBTextResult, colorblind: bool) -> str:
    """Render a text prediction result as an html string.

    Args:
        result: the result to render
        colorblind: if set to true a deuteranopia friendly color scheme is used

    Returns:
        html string
    """
    k = round(np.median([res.k for res in result.token_results]))
    true = [r.correct_token.token_str for r in result.token_results]
    preds = [
        sorted(
            [(tp.log_probability, tp.token) for tp in t.token_probabilities],
            key=lambda t_: t_[0],
            reverse=True,
        )
        for t in result.token_results
    ]

    colormaps: tuple[Colormap, Colormap] = (
        (_get_colormap("Reds"), _get_colormap("Greens"))
        if not colorblind
        else (_get_colormap("Oranges"), _get_colormap("Blues"))
    )

    true_html: Element = tr(style="font-size: x-large")[
        [th[_visualize_whitespace(t)] for t in true]
    ]
    pred_html: list[Element] = [
        tr[
            *[
                _style_pred(p[i], t, colormaps) if i < len(p) else td
                for p, t in zip(preds, true, strict=True)
            ],
        ]
        for i in range(k)
    ]

    l = len(result.token_results)  # noqa: E741

    acc = table(style="font-size: medium; font-weight: bold")[
        tr[
            td["Top 1"],
            td[f"{result.top_1_acc:.2f}"],
            td[f"({round(result.top_1_acc * l)}/{l})"],
        ],
        tr[
            td[f"Top {k}"],
            td[f"{result.top_k_acc:.2f}"],
            td[f"({round(result.top_k_acc * l)}/{l})"],
        ],
    ]

    return str(
        div[
            span(style="font-size: medium")[f"ID: {result.sample.sample_id}"],
            table[true_html, pred_html],
            table()[
                tr(style="font-size: medium; text-align: left")[
                    th["Colormaps"],
                    th(style="width: 3ex"),  # dummy column to create distance
                    th["Accuracy"],
                ],
                tr[
                    td[_create_colorbars(colormaps)],
                    td,  # dummy again
                    td[acc],
                ],
            ],
        ]
    )


def visualize_prediction_process(
    result: DBTextResult, augmentation: DBAugmentation, index: int, colorblind: bool
) -> str:
    """Render a text prediction result as an html string.

    Args:
        result: the result to render
        augmentation: augmentation to use
        index: positition of token generation to visualize
        colorblind: if set to true a deuteranopia friendly color scheme is used

    Returns:
        html string
    """
    assert index >= 0
    assert index <= len(result.token_results)

    k = round(np.median([res.k for res in result.token_results]))
    true = [r.correct_token.token_str for r in result.token_results]
    preds = [
        sorted(
            [(tp.log_probability, tp.token) for tp in t.token_probabilities],
            key=lambda t_: t_[0],
            reverse=True,
        )
        for t in result.token_results
    ]

    colormaps: tuple[Colormap, Colormap] = (
        (_get_colormap("Reds"), _get_colormap("Greens"))
        if not colorblind
        else (_get_colormap("Oranges"), _get_colormap("Blues"))
    )

    prompt: Element = div(style="font-size: x-large")[
        augmentation.apply("".join(true[:index]))
    ]

    ground_truth_col = _color_to_html(colormaps[1](0.7))
    ground_truth: Element = tr[
        th(
            style=f"background: light-gray; font-size: x-large; color: {
                ground_truth_col
            }"
        )[_visualize_whitespace(true[index])]
    ]

    pred_html: list[Element] = [
        tr[
            _style_pred(preds[index][i], true[index], colormaps)
            if i < len(preds[index])
            else td,
        ]
        for i in range(k)
    ]

    l = len(result.token_results)  # noqa: E741

    acc = table(style="font-size: medium; font-weight: bold")[
        tr[
            td["Top 1"],
            td[f"{result.top_1_acc:.2f}"],
            td[f"({round(result.top_1_acc * l)}/{l})"],
        ],
        tr[
            td[f"Top {k}"],
            td[f"{result.top_k_acc:.2f}"],
            td[f"({round(result.top_k_acc * l)}/{l})"],
        ],
    ]

    return str(
        div[
            span(style="font-size: medium")[f"ID: {result.sample.sample_id}"],
            prompt,
            table[ground_truth, pred_html],
            table()[
                tr(style="font-size: medium; text-align: left")[
                    th["Colormaps"],
                    th(style="width: 3ex"),  # dummy column to create distance
                    th["Accuracy"],
                ],
                tr[
                    td[_create_colorbars(colormaps)],
                    td,  # dummy again
                    td[acc],
                ],
            ],
        ]
    )
