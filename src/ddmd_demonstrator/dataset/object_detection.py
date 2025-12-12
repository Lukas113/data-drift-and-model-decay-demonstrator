"""Datasets for object detection evaluation tasks."""

import collections
import json
import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from glob import glob
from itertools import chain
from pathlib import Path
from typing import Any, ClassVar, Final, Literal, NewType, override
from warnings import warn
from xml.etree.ElementTree import Element as ET_Element, parse as ET_parse

import requests
from PIL import Image
from pydantic import BaseModel
from serde.toml import from_toml, to_toml

from ddmd_demonstrator.registry import Registry
from ddmd_demonstrator.task.object_detection import (
    BoundingBox,
    Category,
    EvaluationImage,
    ObjectDetectionResult,
)

ObjectID = NewType("ObjectID", str)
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
    def download(cls, url: str, dst: str | Path, chunk_size: int = 128) -> None:
        """Download utility function.

        Args:
            url: GET `url`
            dst: destination path
            chunk_size: download chunk-size
        """
        r = requests.get(url, stream=True)
        with open(dst, "wb") as fd:
            for chunk in r.iter_content(chunk_size=chunk_size):
                fd.write(chunk)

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


class ImageAnnotations(BaseModel):
    """Image annotations."""

    img_id: ObjectID
    img_file: str | Path
    annotations: list[ObjectDetectionResult]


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
        self.images: list[tuple[ObjectID, Path]] = [
            (ObjectID(str(img["id"])), root_path / img["file_name"])
            for img in sorted(annotations["images"], key=lambda ann: ann["id"])
        ]

        self.results: dict[ObjectID, list[ObjectDetectionResult]] = {
            img_id: [] for img_id, _ in self.images
        }
        for ann in annotations["annotations"]:
            bb = ann["bbox"]
            res = ObjectDetectionResult(
                confidence="groundtruth",
                label=self._categories[CategoryID(str(ann["category_id"]))],
                bbox=BoundingBox(x=bb[0], y=bb[1], w=bb[2], h=bb[3]),
            )
            self.results[ObjectID(str(ann["image_id"]))].append(res)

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


@datasets.register("Coco Validation")
class CocoValDataset(CocoDataset):
    """Coco Validation Dataset."""

    @property
    @override
    def shortname(self) -> str:
        return "Coco-val"


class VOCDataset(ObjectDetectionDataset):
    """PascalVOC dataset."""

    _UL_ASSETS_URL: Final[str] = (
        "https://github.com/ultralytics/assets/releases/download/v0.0.0"
    )
    TRAIN_VAL_2007_URL: Final[str] = f"{_UL_ASSETS_URL}/VOCtest_06-Nov-2007.zip"
    TEST_2007_URL: Final[str] = f"{_UL_ASSETS_URL}/VOCtrainval_06-Nov-2007.zip"
    TRAIN_VAL_2012_URL: Final[str] = f"{_UL_ASSETS_URL}/VOCtrainval_11-May-2012.zip"

    # split-set in subclass, possible values in `ImageSets/Main/*.txt`
    _SPLIT: Literal[  # (e.g. train.txt, val.txt, dog_val.txt, ...)
        "train", "val", "trainval"
    ]
    VOC_CLASSES: ClassVar[dict[str, int]] = {  # alphabetically ordered
        "aeroplane": 0,
        "bicycle": 1,
        "bird": 2,
        "boat": 3,
        "bottle": 4,
        "bus": 5,
        "car": 6,
        "cat": 7,
        "chair": 8,
        "cow": 9,
        "diningtable": 10,
        "dog": 11,
        "horse": 12,
        "motorbike": 13,
        "person": 14,
        "pottedplant": 15,
        "sheep": 16,
        "sofa": 17,
        "train": 18,
        "tvmonitor": 19,
    }

    def __init__(
        self,
        root_path: Path | str,
    ) -> None:
        """Create a new dataset instance.

        `cls.download` may be used to get the dataset as zip archive.

        Args:
            root_path: path to dataset root

        Raises:
            FileNotFoundError: In case dir structure in `root_path` is unexpected.
        """
        super().__init__()
        annotations_dir = os.path.join(root_path, "Annotations")
        images_dir = os.path.join(root_path, "JPEGImages")
        splits_dir = os.path.join(root_path, "ImageSets", "Main")
        if (
            not os.path.exists(annotations_dir)
            or not os.path.exists(images_dir)
            or not os.path.exists(splits_dir)
        ):
            err_msg = f"Expected `Annotations`, `JPEGImages` & `ImageSets/Main` in {root_path}"  # noqa: E501
            raise FileNotFoundError(err_msg)
        split_file = f"{self._SPLIT}.txt"
        split_f = os.path.join(splits_dir, split_file)
        with open(os.path.join(split_f), encoding="utf-8") as f:
            file_names = [x.strip() for x in f.readlines()]
        self.images: list[tuple[ObjectID, Path]] = [
            (
                ObjectID(file_name),
                Path(os.path.join(images_dir, f"{file_name}.jpg")),
            )
            for file_name in file_names
        ]
        self.results: dict[ObjectID, list[ObjectDetectionResult]] = {
            ObjectID(file_name): self.get_img_obj_anns(
                xml=os.path.join(annotations_dir, f"{file_name}.xml")
            )
            for file_name in file_names
        }
        assert len(self.images) == len(self.results)

    @classmethod
    def get_img_obj_anns(cls, xml: str | Path) -> list[ObjectDetectionResult]:
        """Gets image annotations of `xml`.

        Args:
            xml: XML to get image annotations.

        Returns:
            Parsed object detection image annotations.
        """
        annotation = cls.parse_voc_xml(ET_parse(xml).getroot())
        img_objects: list[dict[str, Any]] = annotation["annotation"]["object"]
        odrs: list[ObjectDetectionResult] = []
        for img_object in img_objects:
            bndbox = img_object["bndbox"]
            xmin, ymin, xmax, ymax = (
                float(bndbox["xmin"]),
                float(bndbox["ymin"]),
                float(bndbox["xmax"]),
                float(bndbox["ymax"]),
            )
            obj_name = img_object["name"]
            odrs.append(
                ObjectDetectionResult(
                    confidence="groundtruth",
                    label=Category(
                        code=cls.VOC_CLASSES[obj_name], description=obj_name
                    ),
                    bbox=BoundingBox(x=xmin, y=ymin, w=xmax - xmin, h=ymax - ymin),
                )
            )
        return odrs

    @classmethod
    def parse_voc_xml(cls, node: ET_Element) -> dict[str, Any]:
        """VOC xml-annotation parsing.

        Args:
            node: node to parse.

        Returns:
            Parsed annotations as dict.
        """
        voc_dict: dict[str, Any] = {}
        children = list(node)
        if children:
            def_dic: dict[str, Any] = collections.defaultdict(list)
            for dc in map(cls.parse_voc_xml, children):
                for ind, v in dc.items():
                    def_dic[ind].append(v)
            if node.tag == "annotation":
                def_dic["object"] = [def_dic["object"]]
            voc_dict = {
                node.tag: {
                    ind: v[0] if len(v) == 1 else v for ind, v in def_dic.items()
                }
            }
        if node.text:
            text = node.text.strip()
            if not children:
                voc_dict[node.tag] = text
        return voc_dict

    @override
    def get_categories(self) -> list[Category]:
        return [
            Category(code=code, description=desc)
            for desc, code in self.VOC_CLASSES.items()
        ]

    @override
    def __len__(self) -> int:
        return len(self.images)

    @override
    def __getitem__(
        self, index: int
    ) -> tuple[EvaluationImage, list[ObjectDetectionResult]]:
        id, img_path = self.images[index]
        return (EvaluationImage(id=id, content=img_path.read_bytes()), self.results[id])


@datasets.register("VOC Train")
class VOCTrainDataset(VOCDataset):
    """PascalVOC Train Dataset."""

    _SPLIT = "train"

    @property
    @override
    def shortname(self) -> str:
        return "VOC-train"


@datasets.register("VOC TrainVal")
class VOCTrainValDataset(VOCDataset):
    """PascalVOC Train Dataset."""

    _SPLIT = "trainval"

    @property
    @override
    def shortname(self) -> str:
        return "VOC-trainval"


@datasets.register("VOC Validation")
class VOCValDataset(VOCDataset):
    """PascalVOC Validation Dataset."""

    _SPLIT = "val"

    @property
    @override
    def shortname(self) -> str:
        return "VOC-val"


class LTDDir(BaseModel):
    """LTD directory model."""

    dir_name: str
    path: str | Path
    split: Literal["train", "val", "test"]
    month: Literal["unknown", "jan", "feb", "mar", "apr", "aug"]


@datasets.register("LTD")
class LTDDataset(ObjectDetectionDataset):
    """Long-Term Thermal Imaging Dataset `https://vap.aau.dk/ltd/`.

    LTD Train, Val & Test Dataset. Just specify `root_path` to where train,
    val and test dirs live. This provides further possibilities to specify
    according subsets.
    """

    LTD_CLASSES: ClassVar[dict[int, str]] = {
        0: "person",
    }

    def __init__(
        self,
        root_path: str | Path,
    ) -> None:
        """Create a new dataset instance.

        Args:
            root_path: dataset root-path (e.g. `testing`)
        """
        super().__init__()
        self.root_path = root_path
        ltd_annotations = self.dir_annotations(root_path=root_path)
        self.images: list[tuple[ObjectID, Path]] = [
            (
                ltd_annotation.img_id,
                Path(ltd_annotation.img_file),
            )
            for ltd_annotation in ltd_annotations
        ]
        self.results: dict[ObjectID, list[ObjectDetectionResult]] = {
            ltd_annotation.img_id: ltd_annotation.annotations
            for ltd_annotation in ltd_annotations
        }

    @classmethod
    def parse_yolo_annotations(
        cls,
        annotations_file: str | Path,
        img_file: str | Path,
    ) -> list[ObjectDetectionResult]:
        """Read YOLO-format annotations from a .txt file.

        Assumes that according .jpeg image-file exists in the same dir.
        Each line must be: class_id cx cy w h (relative)

        Args:
            annotations_file: annotations txt file
            img_file: .jpg image file matching `annotations_file`

        Raises:
            ValueError: In case of unexpected file format or content

        Returns:
            [{class_id, x, y, w, h}, ...] in absolute pixel values.
        """
        annotations: list[ObjectDetectionResult] = []
        if not str(annotations_file).endswith(".txt"):
            err_msg = f"Expected {annotations_file=} to be .txt"
            raise ValueError(err_msg)
        if not str(img_file).endswith(".jpg"):
            err_msg = f"Expected {img_file=} to be .jpg"
            raise ValueError(err_msg)
        img = Image.open(img_file)

        with open(annotations_file, encoding="utf-8") as f:
            for line_no, line_ in enumerate(f, start=1):
                line = line_.strip()
                if not line:
                    continue

                parts = line.split()
                if len(parts) != 5:
                    err_msg = f"Invalid YOLO annotation format at {line_no=} in {annotations_file}"  # noqa: E501
                    raise ValueError(err_msg)

                class_id = int(parts[0])
                cx, cy, w, h = map(float, parts[1:])
                w_abs, h_abs = round(w * img.width), round(h * img.height)
                x_abs = round(cx * img.width - w_abs / 2)
                y_abs = round(cy * img.height - h_abs / 2)
                annotations.append(
                    ObjectDetectionResult(
                        confidence="groundtruth",
                        label=Category(
                            code=class_id, description=cls.LTD_CLASSES[class_id]
                        ),
                        bbox=BoundingBox(
                            x=x_abs,
                            y=y_abs,
                            w=w_abs,
                            h=h_abs,
                        ),
                    )
                )
        return annotations

    @classmethod
    def dir_annotations(cls, root_path: str | Path) -> list[ImageAnnotations]:
        """Gets LTD annotations from `root_path`.

        Args:
            root_path: top root-dir to get annotations from (e.g. `training`)

        Returns:
            image with according annotations infos
        """
        annotations_files = glob(f"{root_path}/**/**.txt", recursive=True)
        ltd_annotations: list[ImageAnnotations] = []
        for annotations_file in annotations_files:
            img_id = ObjectID(
                str(annotations_file).split(os.path.sep)[-1].split(".txt")[0]
            )
            img_file = f"{str(annotations_file).split('.txt')[0]}.jpg"
            try:
                gt = cls.parse_yolo_annotations(
                    annotations_file=annotations_file,
                    img_file=img_file,
                )
                ltd_annotations.append(
                    ImageAnnotations(
                        img_id=img_id,
                        img_file=img_file,
                        annotations=gt,
                    )
                )
            except FileNotFoundError:
                wmsg = (
                    f"According .jpg file not found for {annotations_file=}, skipping"
                )
                warn(wmsg, category=RuntimeWarning, stacklevel=2)
                continue
        assert len(ltd_annotations) > 0
        return ltd_annotations

    def data_dirs(self) -> list[LTDDir]:
        """LTD directories utility function for subset creation.

        Returns:
            ltd directories
        """
        data_dirs = [
            LTDDir(dir_name="validation", path="", split="val", month="unknown"),
            LTDDir(dir_name="Aug Month", path="", split="test", month="aug"),
            LTDDir(dir_name="Apr Month", path="", split="test", month="apr"),
            LTDDir(dir_name="Jan Month", path="", split="test", month="jan"),
            LTDDir(dir_name="Feb Day", path="", split="train", month="feb"),
            LTDDir(dir_name="Feb Week", path="", split="train", month="feb"),
            LTDDir(dir_name="Feb Month", path="", split="train", month="feb"),
            LTDDir(dir_name="Mar Week", path="", split="train", month="mar"),
        ]
        for d in Path(self.root_path).rglob("*"):
            if d.is_dir():
                for data_dir in data_dirs:
                    if str(d).endswith(data_dir.dir_name):
                        data_dir.path = d
        assert all(data_dir.path != "" for data_dir in data_dirs)
        return data_dirs

    @override
    def get_subsets(self) -> list[Subset]:
        data_dirs = self.data_dirs()
        train_subset = Subset(
            "train",
            [
                annotation.img_id
                for annotation in chain(
                    *[
                        self.dir_annotations(data_dir.path)
                        for data_dir in data_dirs
                        if data_dir.split == "train"
                    ]
                )
            ],
        )
        assert train_subset.ids

        test_subset = Subset(
            "test",
            [
                annotation.img_id
                for annotation in chain(
                    *[
                        self.dir_annotations(data_dir.path)
                        for data_dir in data_dirs
                        if data_dir.split == "test"
                    ]
                )
            ],
        )
        assert test_subset.ids

        winter_subset = Subset(
            "winter",
            [
                annotation.img_id
                for annotation in chain(
                    *[
                        self.dir_annotations(data_dir.path)
                        for data_dir in data_dirs
                        if data_dir.month in ["jan", "feb"]
                    ]
                )
            ],
        )
        assert winter_subset.ids

        spring_subset = Subset(
            "spring",
            [
                annotation.img_id
                for annotation in chain(
                    *[
                        self.dir_annotations(data_dir.path)
                        for data_dir in data_dirs
                        if data_dir.month in ["mar", "apr"]
                    ]
                )
            ],
        )
        assert spring_subset.ids

        summer_subset = Subset(
            "summer",
            [
                annotation.img_id
                for annotation in chain(
                    *[
                        self.dir_annotations(data_dir.path)
                        for data_dir in data_dirs
                        if data_dir.month in ["aug"]
                    ]
                )
            ],
        )
        assert summer_subset.ids

        return [train_subset, test_subset, winter_subset, spring_subset, summer_subset]

    @override
    def get_categories(self) -> list[Category]:
        return [
            Category(code=code, description=desc)
            for code, desc in self.LTD_CLASSES.items()
        ]

    @override
    def __len__(self) -> int:
        return len(self.images)

    @override
    def __getitem__(
        self, index: int
    ) -> tuple[EvaluationImage, list[ObjectDetectionResult]]:
        id, img_path = self.images[index]
        return (EvaluationImage(id=id, content=img_path.read_bytes()), self.results[id])

    @property
    @override
    def shortname(self) -> str:
        return "LTD"


@datasets.register("Gstaad")
class Gstaad(ObjectDetectionDataset):
    """Gstaad airport dataset."""

    GSTAAD_CLASSES: ClassVar[dict[str, int]] = {
        "person": 0,
        "car": 1,
        "airplane": 2,
        "helicopter": 3,
    }

    def __init__(
        self,
        root_path: str | Path,
        annotations_path: str | Path,
    ) -> None:
        """Create a new dataset instance.

        Args:
            root_path: dataset root-path where the images are located
            annotations_path: annotations json
        """
        super().__init__()
        self.root_path = root_path
        self.annotations_path = annotations_path
        gstaad_annotations = self.annotations()
        self.images: list[tuple[ObjectID, Path]] = [
            (
                gstaad_annotation.img_id,
                Path(gstaad_annotation.img_file),
            )
            for gstaad_annotation in gstaad_annotations
        ]
        self.results: dict[ObjectID, list[ObjectDetectionResult]] = {
            gstaad_annotation.img_id: gstaad_annotation.annotations
            for gstaad_annotation in gstaad_annotations
        }

    def annotations(
        self,
    ) -> list[ImageAnnotations]:
        """Extracts image annotations from `annotations_path` json.

        Returns:
            image annotations of dataset
        """
        dataset_annotations: list[ImageAnnotations] = []
        annotations = json.loads(
            Path(self.annotations_path).read_text(encoding="utf-8")
        )
        for img_annotations in annotations:
            dataset_annotations.append(
                self.extract_annotations(annotations=img_annotations)
            )
        return dataset_annotations

    def extract_annotations(
        self,
        annotations: dict[str, Any],
    ) -> ImageAnnotations:
        """Extracts image annotations from `annotations` dict.

        Args:
            annotations: annotations dict

        Returns:
            extracted image annotations.
        """
        img_filename: str = annotations["data"]["image"].split("/")[-1]
        img_id = ObjectID(img_filename.split(".jpg")[0])
        img_file = Path(os.path.join(self.root_path, img_filename))
        img = Image.open(img_file)  # img-load getitem may be preferred if set is larger
        assert len(annotations["annotations"]) == 1
        img_objects_annotations: list[dict[str, Any]] = annotations["annotations"][0][
            "result"
        ]
        odrs: list[ObjectDetectionResult] = []
        for img_object in img_objects_annotations:
            bbox_info = img_object["value"]  # coordinates are in [0-100] in % json
            if not all(
                k in bbox_info for k in ["x", "y", "width", "height", "rectanglelabels"]
            ):
                continue
            categories = bbox_info["rectanglelabels"]
            assert len(categories) == 1
            category_str = categories[0]
            odrs.append(
                ObjectDetectionResult(
                    confidence="groundtruth",
                    label=Category(
                        code=self.GSTAAD_CLASSES[category_str], description=category_str
                    ),
                    bbox=BoundingBox(
                        x=float(bbox_info["x"]) * img.width / 100,
                        y=float(bbox_info["y"]) * img.height / 100,
                        w=float(bbox_info["width"]) * img.width / 100,
                        h=float(bbox_info["height"]) * img.height / 100,
                    ),
                )
            )
        return ImageAnnotations(
            img_id=img_id,
            img_file=img_file,
            annotations=odrs,
        )

    @override
    def get_categories(self) -> list[Category]:
        return [
            Category(code=code, description=desc)
            for desc, code in self.GSTAAD_CLASSES.items()
        ]

    @override
    def __len__(self) -> int:
        return len(self.images)

    @override
    def __getitem__(
        self, index: int
    ) -> tuple[EvaluationImage, list[ObjectDetectionResult]]:
        id, img_path = self.images[index]
        return (EvaluationImage(id=id, content=img_path.read_bytes()), self.results[id])

    @property
    @override
    def shortname(self) -> str:
        return "Gstaad-airport"
