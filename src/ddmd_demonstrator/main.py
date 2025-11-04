"""Main evaluation script."""

from ddmd_demonstrator.dataset import DemonstratorDataset
import httpx
from pydantic import TypeAdapter

from ddmd_demonstrator.tasks import ModelInfo
from ddmd_demonstrator.utils import batch


class Model[T_in, T_out]:
    """REST client for model evaluation."""

    def __init__(self, url: str) -> None:
        """Create a new client.

        Args:
            url: base url of the model
        """
        super().__init__()
        self.url = url.rstrip("/")

    def get_modelinfo(self) -> ModelInfo:
        """Request model information."""
        response = httpx.get(self.url + "/info")
        response.raise_for_status()

        adapter = TypeAdapter(ModelInfo)
        return adapter.validate_python(response.json())

    def run(self, it: list[T_in]) -> list[T_out]:
        """Run inference for a batch of data."""
        response = httpx.post(self.url + "/run", json=it)
        response.raise_for_status()

        adapter = TypeAdapter(list[T_out])
        return adapter.validate_python(response.json())


def evaluate[T_in, T_out](
    dataset: DemonstratorDataset[T_in, T_out],
    model: Model[T_in, T_out],
) -> None:
    """Evaluate the model on the dataset."""
    model_ins: list[T_in]
    model_targets: list[T_out]
    for model_ins, model_targets in batch(dataset, batchsize=10):
        model.run(model_ins)
        print(model_targets)
