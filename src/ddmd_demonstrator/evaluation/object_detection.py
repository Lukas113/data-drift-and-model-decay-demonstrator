"""Evaluation for object detection."""

from collections.abc import Mapping
from typing import TypedDict

import torch
from sqlmodel import Session, select
from torch import Tensor
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from ddmd_demonstrator.persistance import (
    Dataset as DBDataset,
    ImageAugmentation as DBAugmentation,
    Model as DBModel,
    ObjectDetectionEvalResult as DBResult,
    ObjectDetectionGroundTruth as DBGroundTruth,
    ObjectDetectionRun as DBRun,
    get_augmentations,
    get_dataset_categories,
    get_datasets,
    get_model_categories,
    get_models,
    get_object_detection_runs,
)


class _DetectionMetricsPred(TypedDict):
    boxes: Tensor
    scores: Tensor
    labels: Tensor


class _DetectionMetricsTarget(TypedDict):
    boxes: Tensor
    labels: Tensor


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

    def list_augmentations(self) -> list[DBAugmentation]:
        """List all available augmentations.

        Returns:
            list of all augmentations
        """
        return get_augmentations(self.session)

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
        self, dataset: DBDataset
    ) -> list[_DetectionMetricsTarget]:
        category_code_by_id = {
            cat.id: cat.code for cat in get_dataset_categories(self.session, dataset)
        }
        stmt = select(DBGroundTruth).where(DBGroundTruth.dataset_id == dataset.id)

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
                "boxes": Tensor(
                    [(r.bbox_x, r.bbox_y, r.bbox_w, r.bbox_h) for r in res]
                ),
                "labels": Tensor([category_code_by_id[r.category_id] for r in res]).to(
                    torch.int
                ),
            }
            for _, res in sorted(results_by_img.items())
        ]

    def _get_results_per_image(
        self,
        run: DBRun,
        label_mapping: Mapping[int, int] | None = None,
    ) -> list[_DetectionMetricsPred]:
        assert run.id is not None

        category_code_by_id = {
            cat.id: label_mapping[cat.code] if label_mapping is not None else cat.code
            for cat in get_model_categories(self.session, run.model)
        }

        stmt = select(DBResult).where(DBResult.run_id == run.id)

        results_by_img: dict[str, list[DBResult]] = {}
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
                "boxes": Tensor(
                    [(r.bbox_x, r.bbox_y, r.bbox_w, r.bbox_h) for r in res]
                ),
                "labels": Tensor([category_code_by_id[r.category_id] for r in res]).to(
                    torch.int
                ),
                "scores": Tensor([r.confidence for r in res]),
            }
            for _, res in sorted(results_by_img.items())
        ]

    def evaluate(
        self, run: DBRun, label_mapping: Mapping[int, int] | None = None
    ) -> float:
        """Evaluate a run.

        Args:
            run: the run to evaluate
            label_mapping: mapping from model labels to dataset labels

        Returns:
            map50
        """
        map_ = MeanAveragePrecision(box_format="xywh")
        preds = self._get_results_per_image(run, label_mapping=label_mapping)
        targets = self._get_ground_truths_per_image(run.dataset)
        metrics = map_.forward(preds=preds, target=targets)
        return metrics["map_50"].item()


def create_intersection_category_mapping(
    dataset: DBDataset,
    model: DBModel,
) -> dict[int, int]:
    """Create a mapping between model categories and dataset categories.

    This function creates a simple mapping by mapping the categories based on the
    name.

    Args:
        dataset: dataset to get the categories from
        model: model to get the categories from

    Returns:
        dictionary mapping model labels to dataset labels
    """
    model_category_ids_by_name = {cat.name: cat.code for cat in model.categories}
    dataset_category_ids_by_name = {cat.name: cat.code for cat in dataset.categories}

    return {
        model_category_ids_by_name[name]: dataset_category_ids_by_name[name]
        for name in model_category_ids_by_name
    }
