"""Definitions of object detection model evaluation interfaces."""

import json
from collections.abc import Sequence
from io import BytesIO
from typing import Annotated, Literal

import httpx
from httpx import Headers
from PIL import Image
from PIL.Image import Image as PILImage
from pydantic import AfterValidator, BaseModel, PlainSerializer, TypeAdapter
from pydantic.json import pydantic_encoder

from ddmd_demonstrator.utils import encode_base64, validate_non_negative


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

    code: Annotated[int, AfterValidator(validate_non_negative)]
    description: str


class BoundingBox(BaseModel):
    """Axis aligned bounding box."""

    x: Annotated[float, AfterValidator(validate_non_negative)]
    """x coordinate (left) of top left corner"""
    y: Annotated[float, AfterValidator(validate_non_negative)]
    """y coordinate (top) of top left corner"""
    w: Annotated[float, AfterValidator(validate_non_negative)]
    h: Annotated[float, AfterValidator(validate_non_negative)]


class ObjectDetectionResult(BaseModel):
    """Result for object detection tasks."""

    confidence: (
        Annotated[float, AfterValidator(validate_non_negative)] | Literal["groundtruth"]
    )
    label: Category
    bbox: BoundingBox


class ObjectDetectionModel:
    """REST client for model evaluation."""

    def __init__(self, url: str, batchsize: int = 1) -> None:
        """Create a new client.

        Args:
            url: base url of the model
            batchsize: batch size for inference
        """
        super().__init__()
        self.url = url.rstrip("/")
        self.batchsize = batchsize

    def get_modelinfo(self) -> ModelInfo:
        """Request model information.

        Returns:
            fetched model info
        """
        response = httpx.get(self.url + "/info", timeout=None)
        response.raise_for_status()

        adapter = TypeAdapter(ModelInfo)
        return adapter.validate_python(response.json())

    def get_categories(self) -> list[Category]:
        """List all categories the model can output.

        Returns:
            list of all categories fetched from the model
        """
        response = httpx.get(self.url + "/categories", timeout=None)
        response.raise_for_status()

        adapter = TypeAdapter(list[Category])
        result = adapter.validate_python(response.json())
        return result

    def run_bytes(self, data: bytes) -> Sequence[Sequence[ObjectDetectionResult]]:
        """Run inference for a batch of data.

        Args:
            data: images encoded as json string

        Returns:
            inference results
        """
        headers = Headers({"Content-Type": "application/json"})
        response = httpx.post(
            self.url + "/run", content=data, headers=headers, timeout=None
        )
        response.raise_for_status()

        adapter = TypeAdapter(list[list[ObjectDetectionResult]])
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
        return self.run_bytes(data)

    def shutdown(self) -> None:
        """Shut down the inference instance."""
        httpx.post(self.url + "/shutdown")
