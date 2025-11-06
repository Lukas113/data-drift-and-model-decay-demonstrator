"""Definitions of model evaluation interfaces."""

from pydantic.json import pydantic_encoder
from PIL import Image
from PIL.Image import Image as PILImage
from httpx import Headers
import json
from io import BytesIO
from typing import Literal
from pydantic import BaseModel, PlainSerializer, TypeAdapter
from typing import Annotated
from ddmd_demonstrator.utils import encode_base64
import httpx
from collections.abc import Sequence


class ModelInfo(BaseModel):
    """Model info object with long and short name."""

    shortname: str
    longname: str


class EvaluationImage(BaseModel):
    """Image class for evaluations.

    Contains the undecoded image bytes and an identifier
    """

    id: str
    content: Annotated[bytes, PlainSerializer(encode_base64)]

    def decode(self) -> PILImage:
        """Decode the content as image.

        Returns:
            content as PIL image
        """
        with BytesIO(self.content) as f:
            return Image.open(f).copy()


class Category(BaseModel):
    """Category for classification tasks."""

    code: int
    description: str


class BoundingBox(BaseModel):
    """Axis aligned bounding box."""

    x: float
    y: float
    w: float
    h: float


class ObjectDetectionResult(BaseModel):
    """Result for object detection tasks."""

    confidence: float | Literal["groundtruth"]
    label: Category
    bbox: BoundingBox


class ObjectDetectionModel:
    """REST client for model evaluation."""

    def __init__(self, url: str) -> None:
        """Create a new client.

        Args:
            url: base url of the model
        """
        super().__init__()
        self.url = url.rstrip("/")

    def get_modelinfo(self) -> ModelInfo:
        """Request model information.

        Returns:
            fetched model info
        """
        response = httpx.get(self.url + "/info")
        response.raise_for_status()

        adapter = TypeAdapter(ModelInfo)
        return adapter.validate_python(response.json())

    def get_categories(self) -> list[Category]:
        """List all categories the model can output.

        Returns:
            list of all categories fetched from the model
        """
        response = httpx.get(self.url + "/categories")
        response.raise_for_status()

        adapter = TypeAdapter(list[Category])
        result = adapter.validate_python(response.json())
        return result

    def run(
        self, batch: Sequence[EvaluationImage]
    ) -> Sequence[Sequence[ObjectDetectionResult]]:
        """Run inference for a batch of data.

        Args:
            batch: batch of images to run inference for

        Returns:
            inference results
        """
        data = json.dumps(batch, default=pydantic_encoder).encode("ascii")
        headers = Headers({"Content-Type": "application/json"})
        response = httpx.post(self.url + "/run", content=data, headers=headers)
        response.raise_for_status()

        adapter = TypeAdapter(list[list[ObjectDetectionResult]])
        result = adapter.validate_python(response.json())
        return result
