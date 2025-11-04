"""Datasets for evaluation tasks."""

from pathlib import Path
import json
from typing import NewType

from typing import override

from abc import ABC, abstractmethod
from ddmd_demonstrator.tasks import (
    BoundingBox,
    Category,
    EvaluationImage,
    ObjectDetectionResult,
)

ImageID = NewType("ImageID", str)
CategoryID = NewType("CategoryID", str)


class DemonstratorDataset[T](ABC):
    """Base class for demonstrator datasets."""

    @property
    @abstractmethod
    def shortname(self) -> str:
        """Shorter, more informal name of the dataset."""

    @property
    @abstractmethod
    def longname(self) -> str:
        """Longer, formal name of the dataset."""

    @abstractmethod
    def __getitem__(self, index: int) -> T: ...

    @abstractmethod
    def __len__(self) -> int: ...


class ObjectDetectionDataset(
    DemonstratorDataset[tuple[EvaluationImage, list[ObjectDetectionResult]]]
):
    """Demonstrator dataset for object detection."""


class Coco128Dataset(ObjectDetectionDataset):
    """Coco 128 Dataset."""

    def __init__(self, root: Path, annotations_path: Path) -> None:
        """Create a new dataset instance.

        Args:
            root: path to dataset root
            annotations_path: path to annotations json file
        """
        super().__init__()
        annotations = json.loads(annotations_path.read_text())
        categories: dict[CategoryID, Category] = {
            CategoryID(str(cat["id"])): Category(
                description=cat["name"], code=cat["id"]
            )
            for cat in annotations["categories"]
        }
        self.images: list[tuple[ImageID, Path]] = [
            (ImageID(str(img["id"])), root / img["file_name"])
            for img in sorted(annotations["images"], key=lambda ann: ann['id'])
        ]

        self.results: dict[ImageID, list[ObjectDetectionResult]] = {
            img_id: [] for img_id, _ in self.images
        }
        for ann in annotations["annotations"]:
            bb = ann["bbox"]
            res = ObjectDetectionResult(
                confidence="groundtruth",
                label=categories[CategoryID(str(ann["category_id"]))],
                bbox=BoundingBox(x=bb[0], y=bb[1], w=bb[2] - bb[0], h=bb[3] - bb[1]),
            )
            self.results[ImageID(str(ann["image_id"]))].append(res)

    @property
    @override
    def shortname(self) -> str:
        return "Coco128"

    @property
    @override
    def longname(self) -> str:
        return "128 Image subset of COCO 2017 train set"

    @override
    def __len__(self) -> int:
        return len(self.images)

    @override
    def __getitem__(
        self, index: int
    ) -> tuple[EvaluationImage, list[ObjectDetectionResult]]:
        id, img_path = self.images[index]
        return (EvaluationImage(id=id, content=img_path.read_bytes()), self.results[id])
