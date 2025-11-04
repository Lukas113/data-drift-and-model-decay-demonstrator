"""Definitions of model evaluation interfaces."""

from pydantic import BaseModel
from typing import Literal
from io import BytesIO
from PIL.Image import Image as PILImage
from PIL import Image


class ModelInfo(BaseModel):
    """Model info object with long and short name."""

    shortname: str
    longname: str


class EvaluationImage(BaseModel):
    """Image class for evaluations.

    Contains the undecoded image bytes and an identifier
    """

    content: bytes
    id: str

    def decode(self) -> PILImage:
        """Decode the content as image."""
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
