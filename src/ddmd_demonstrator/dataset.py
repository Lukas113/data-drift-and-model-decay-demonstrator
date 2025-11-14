"""Datasets for evaluation tasks."""

import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, NewType, override

from serde.toml import from_toml, to_toml

from ddmd_demonstrator.registry import Registry
from ddmd_demonstrator.tasks import (
    BoundingBox,
    Category,
    EvaluationImage,
    ObjectDetectionResult,
)

ObjectID = NewType("ObjectID", str)
ImageID = NewType("ImageID", ObjectID)
CategoryID = NewType("CategoryID", str)


@dataclass
class Subset:
    """Subset of a dataset."""

    name: str
    ids: list[ObjectID]


@dataclass
class SubsetConfig:
    """Subset configuration of a dataset."""

    subsets: list[Subset]


class DemonstratorDataset[T_in, T_out](ABC):
    """Base class for demonstrator datasets."""

    _longname: str

    @property
    @abstractmethod
    def shortname(self) -> str:
        """Shorter, more informal name of the dataset."""

    @property
    def longname(self) -> str:
        """Longer, formal name of the dataset."""
        return type(self)._longname

    @abstractmethod
    def __getitem__(self, index: int) -> tuple[T_in, T_out]: ...

    def get_subsets(self) -> list[Subset]:
        """Method to get all subsets of a dataset.

        Returns:
            list of all subsets
        """
        return []

    @classmethod
    def load_subsets(cls, conf: Path | str | None = None) -> list[Subset]:
        """Subset definition, where `{<subset-id>:[<did1>, <did2>, ...], ...}`.

        Args:
            conf: yaml or toml file with subset definition.

        Returns:
            subsets.
        """
        if conf is None:
            return []

        conf = Path(conf)
        return from_toml(SubsetConfig, conf.read_text()).subsets

    @classmethod
    def dump_subsets(
        cls,
        conf: Path | str,
        subsets: list[Subset],
    ) -> None:
        """Dumps `subsets` into `conf` toml.

        Args:
            conf: toml filepath.
            subsets: subsets `{<subset-id>:[<did1>, <did2>, ...], ...}`.
        """
        conf = Path(conf)
        assert conf.name.endswith(".toml")

        conf.write_text(to_toml(SubsetConfig(subsets)))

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
    *,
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


class DatasetRegistry(Registry[type[DemonstratorDataset[Any, Any]]]):
    """Registry for all dataset classes."""

    @override
    def before_registration(
        self,
        to_be_registered: type[DemonstratorDataset[Any, Any]],
        identifier: str,
        _kwargs: dict[str, Any],
    ) -> type[DemonstratorDataset[Any, Any]]:
        to_be_registered._longname = identifier
        return to_be_registered


datasets: Final[DatasetRegistry] = DatasetRegistry()


class CocoDataset(ObjectDetectionDataset):
    """Coco Dataset."""

    def __init__(self, root_path: Path | str, annotations_path: Path | str) -> None:
        """Create a new dataset instance.

        Dataset and annotations: `https://cocodataset.org/#download`

        Args:
            root_path: path to dataset root
            annotations_path: path to annotations json file.
                json spec see `https://labelformat.com/formats/object-detection/coco/`
                coco128: `https://github.com/developer0hye/COCO128/tree/main/annotations`
        """
        super().__init__()

        root_path = Path(root_path)
        annotations_path = Path(annotations_path)
        annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
        self._categories: dict[CategoryID, Category] = {
            CategoryID(str(cat["id"])): Category(
                description=cat["name"], code=cat["id"]
            )
            for cat in annotations["categories"]
        }
        self.images: list[tuple[ImageID, Path]] = [
            (ImageID(ObjectID(str(img["id"]))), root_path / img["file_name"])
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
                bbox=BoundingBox(x=bb[0], y=bb[1], w=bb[2], h=bb[3]),
            )
            self.results[ImageID(ObjectID(str(ann["image_id"])))].append(res)

    @override
    def get_subsets(self) -> list[Subset]:
        person_subset = Subset(
            "person",
            [
                img_id
                for img_id, detections in self.results.items()
                if any(d.label.description == "person" for d in detections)
            ],
        )
        assert person_subset.ids

        traffic_light_subset = Subset(
            "traffic light",
            [
                img_id
                for img_id, detections in self.results.items()
                if any(d.label.description == "traffic light" for d in detections)
            ],
        )

        assert traffic_light_subset.ids
        return [person_subset, traffic_light_subset]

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


@datasets.register("Coco128 Validation")
class Coco128Dataset(CocoDataset):
    """Coco 128 Dataset."""

    @property
    @override
    def shortname(self) -> str:
        return "Coco128"


@datasets.register("Coco Train")
class CocoTrainDataset(CocoDataset):
    """Coco Train Dataset."""

    @property
    @override
    def shortname(self) -> str:
        return "Coco-train"


@datasets.register("Coco128 Validation")
class CocoValDataset(CocoDataset):
    """Coco Validation Dataset."""

    @property
    @override
    def shortname(self) -> str:
        return "Coco-val"
