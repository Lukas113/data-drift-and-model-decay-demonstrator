"""Datasets for text completion tasks."""

import json
from pathlib import Path
from typing import Any, Final, override

from ddmd_demonstrator.dataset.common import DemonstratorDataset, ObjectID, Subset
from ddmd_demonstrator.registry import Registry
from ddmd_demonstrator.task.text_completion import Sample


class TextCompletionDataset(DemonstratorDataset[Sample]):
    """Demonstrator dataset for object detection."""


class TextCompletionDatasetRegistry(Registry[type[DemonstratorDataset[Sample]]]):
    """Registry for all dataset classes."""

    @override
    def before_registration(
        self,
        to_be_registered: type[DemonstratorDataset[Sample]],
        identifier: str,
        _kwargs: dict[str, Any],
    ) -> type[DemonstratorDataset[Sample]]:
        to_be_registered._longname = identifier
        return to_be_registered


datasets: Final[TextCompletionDatasetRegistry] = TextCompletionDatasetRegistry()


@datasets.register("SwissDial 1.1")
class SwissDialDataset(TextCompletionDataset):
    """SwissDial Dataset."""

    def __init__(self, json_path: str | Path) -> None:
        """Create a new dataset instance.

        Dataset and annotations:
        `https://mtc.ethz.ch/publications/open-source/swiss-dial.html`

        Args:
            json_path: path to text annotations json
        """
        super().__init__()

        json_path = Path(json_path)

        self.samples: list[tuple[str, str]] = []
        self._subsets: dict[str, list[str]] = {}
        for sample in json.loads(json_path.read_text()):
            original_id = int(sample["id"])
            for key, value in sample.items():
                if key.startswith(("ch", "de")):
                    demonstrator_sample_id = f"{original_id}_{key}"
                    self._subsets.setdefault(key, []).append(demonstrator_sample_id)
                    self.samples.append((demonstrator_sample_id, value))

    @property
    @override
    def shortname(self) -> str:
        return "SwissDial"

    @override
    def get_subsets(self) -> list[Subset]:
        return [
            Subset(name, [ObjectID(id_) for id_ in ids])
            for name, ids in self._subsets.items()
        ]

    @override
    def __len__(self) -> int:
        return len(self.samples)

    @override
    def __getitem__(self, index: int) -> Sample:
        id, text = self.samples[index]
        return Sample(id=id, text=text)


@datasets.register("SwissDial first 10 samples")
class SwissDialDataset10(SwissDialDataset):
    """Tiny subset of the SwissDial Dataset."""

    def __init__(self, json_path: str | Path) -> None:
        """Create a new dataset instance.

        Dataset and annotations:
        `https://mtc.ethz.ch/publications/open-source/swiss-dial.html`

        Args:
            json_path: path to text annotations json
        """
        super().__init__(json_path)
        self.samples = self.samples[: 10 * len(self._subsets)]

        sample_ids = {id for id, _ in self.samples}

        for _, ids in self._subsets.items():
            for id in reversed(ids):
                if id not in sample_ids:
                    ids.remove(id)

        self._subsets = {name: ids for name, ids in self._subsets.items() if ids}

    @property
    @override
    def shortname(self) -> str:
        return "SwissDial10"


@datasets.register("SwissDial first 100 samples")
class SwissDialDataset100(SwissDialDataset):
    """Small subset of the SwissDial Dataset."""

    def __init__(self, json_path: str | Path) -> None:
        """Create a new dataset instance.

        Dataset and annotations:
        `https://mtc.ethz.ch/publications/open-source/swiss-dial.html`

        Args:
            json_path: path to text annotations json
        """
        super().__init__(json_path)
        self.samples = self.samples[: 100 * len(self._subsets)]

        sample_ids = {id for id, _ in self.samples}

        for _, ids in self._subsets.items():
            for id in reversed(ids):
                if id not in sample_ids:
                    ids.remove(id)

        self._subsets = {name: ids for name, ids in self._subsets.items() if ids}

    @property
    @override
    def shortname(self) -> str:
        return "SwissDial100"
