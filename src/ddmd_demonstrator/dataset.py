"""Datasets for evaluation tasks."""

from pathlib import Path
from collections.abc import Sequence, Iterable, Callable
import json
from typing import NewType

from typing import override

from collections.abc import Iterator
from abc import ABC, abstractmethod
from ddmd_demonstrator.tasks import (
    BoundingBox,
    Category,
    EvaluationImage,
    ObjectDetectionResult,
)

ImageID = NewType("ImageID", str)
CategoryID = NewType("CategoryID", str)


class DemonstratorDataset[T_in, T_out](ABC):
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
    def __getitem__(self, index: int) -> tuple[T_in, T_out]: ...

    @abstractmethod
    def __len__(self) -> int: ...

    def __iter__(self) -> Iterator[tuple[T_in, T_out]]:
        self._current = 0
        return self

    def __next__(self) -> tuple[T_in, T_out]:
        if self._current < len(self):
            res = self[self._current]
            self._current += 1
            return res
        else:
            raise StopIteration()


class ObjectDetectionDataset(
    DemonstratorDataset[EvaluationImage, list[ObjectDetectionResult]]
):
    """Demonstrator dataset for object detection."""

    @abstractmethod
    def get_categories(self) -> list[Category]:
        """Get a list of all categories in the dataset."""


def batch[T_in, T_out](
    dataset: DemonstratorDataset[T_in, T_out],
    batchsize: int,
    input_filter: Callable[[T_in], bool],
    drop_last: bool = False,
) -> Iterable[tuple[Sequence[T_in], Sequence[T_out]]]:
    """Create batches of size n from an iterable of 2-tuples.

    Args:
        dataset: dataset to create batches from
        batchsize: size of all batches. The last batch can be smaller if `drop_last` is
                   set to True
        input_filter: Function to decide if an input element should be kept or not
        drop_last: wether to allow one smaller batch or drop it

    Yields:
        tuples of lists of T_in and T_out

    Raises:
        ValueError: if batchsize is not positive
    """
    if batchsize <= 0:
        msg = f"batchsize must be positive but was {batchsize}"
        raise ValueError(msg)

    accs: tuple[list[T_in], list[T_out]] = ([], [])
    for it0, it1 in dataset:
        if input_filter(it0):
            accs[0].append(it0)
            accs[1].append(it1)

        if len(accs[0]) == batchsize:
            yield accs
            accs = ([], [])

    if accs[0] and not drop_last:
        yield accs


class Coco128Dataset(ObjectDetectionDataset):
    """Coco 128 Dataset."""

    def __init__(self, root: Path, annotations_path: Path) -> None:
        """Create a new dataset instance.

        Args:
            root: path to dataset root
            annotations_path: path to annotations json file
        """
        super().__init__()
        annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
        self._categories: dict[CategoryID, Category] = {
            CategoryID(str(cat["id"])): Category(
                description=cat["name"], code=cat["id"]
            )
            for cat in annotations["categories"]
        }
        self.images: list[tuple[ImageID, Path]] = [
            (ImageID(str(img["id"])), root / img["file_name"])
            for img in sorted(annotations["images"], key=lambda ann: ann["id"])
        ]

        self.results: dict[ImageID, list[ObjectDetectionResult]] = {
            img_id: [] for img_id, _ in self.images
        }
        for ann in annotations["annotations"]:
            bb = ann["bbox"]
            res = ObjectDetectionResult(
                confidence="groundtruth",
                label=self._categories[CategoryID(str(ann["category_id"]))],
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
    def get_categories(self) -> list[Category]:
        return list(self._categories.values())

    @override
    def __len__(self) -> int:
        return len(self.images)

    @override
    def __getitem__(
        self, index: int
    ) -> tuple[EvaluationImage, list[ObjectDetectionResult]]:
        id, img_path = self.images[index]
        return (EvaluationImage(id=id, content=img_path.read_bytes()), self.results[id])
