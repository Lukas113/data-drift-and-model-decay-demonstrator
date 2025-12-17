"""Datasets for object detection evaluation tasks."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import NewType

import requests
from serde.toml import from_toml, to_toml

ObjectID = NewType("ObjectID", str)


@dataclass
class Subset:
    """Subset of a dataset."""

    name: str
    ids: list[ObjectID]


@dataclass
class SubsetConfig:
    """Subset configuration of a dataset."""

    subsets: list[Subset]


class DemonstratorDataset[T](ABC):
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
    def __getitem__(self, index: int) -> T: ...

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

    def __iter__(self) -> Iterator[T]:
        self._current = 0
        return self

    def __next__(self) -> T:
        if self._current < len(self):
            res = self[self._current]
            self._current += 1
            return res
        else:
            raise StopIteration()
