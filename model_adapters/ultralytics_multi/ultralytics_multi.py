from __future__ import annotations
from typing import Any
from base64 import b64decode
from typing import TYPE_CHECKING
from flask import Flask, request
from PIL import Image
from io import BytesIO
from ultralytics import YOLO


if TYPE_CHECKING:
    from ultralytics.engine.results import Results
    from PIL.Image import Image as PILImage
    from torch import Tensor

from pydantic import BaseModel

app = Flask(__name__)
models: dict[str, YOLO] = {}


class BoundingBox(BaseModel):
    x: float
    y: float
    w: float
    h: float

    @staticmethod
    def from_xywh_tensor(xywh: Tensor) -> BoundingBox:
        return BoundingBox(
            **{ident: float(coord) for ident, coord in zip("xywh", xywh, strict=True)}
        )


class Category(BaseModel):
    description: str
    code: int


class DetectionResult(BaseModel):
    confidence: float
    label: Category
    bbox: BoundingBox


def get_model(name: str) -> YOLO:
    if name not in models:
        models[name] = YOLO(name)

    return models[name]


@app.route("/<string:model_name>/info")
def info(model_name: str):
    # get the model just to create a crash in case the model is not valid
    get_model(model_name)

    return {"shortname": model_name, "longname": f"Ultralytics {model_name}"}


@app.route("/<string:model_name>/categories")
def categories(model_name: str) -> list[dict[str, Any]]:
    model = get_model(model_name)
    results: Results = model([Image.new(size=(100, 100), mode="RGB")])
    return [
        Category(code=code, description=name).model_dump()
        for code, name in results[0].names.items()
    ]


@app.route("/<string:model_name>/run", methods=["POST"])
def run(model_name: str) -> list[list[dict[str, Any]]]:
    request_data = request.json
    assert request_data is not None

    # request body contains a batch of images
    images = [decode_image(img["content"]) for img in request_data]

    # run inference on images
    model = get_model(model_name)
    results = model(images)

    # postprocess results
    return [convert_result(res) for res in results]


def decode_image(base64_data: str) -> PILImage:
    data = b64decode(base64_data.encode("ascii"))
    with BytesIO(data) as buffer:
        return Image.open(buffer).copy()


def convert_result(result: Results) -> list[dict[str, Any]]:
    assert result.boxes is not None

    return [
        DetectionResult(
            label=Category(
                code=(cls_int := int(cls_)),
                description=result.names[cls_int],
            ),
            confidence=float(conf),
            bbox=BoundingBox.from_xywh_tensor(xywh),
        ).model_dump()
        for conf, cls_, xywh in zip(
            result.boxes.conf, result.boxes.cls, result.boxes.xywh, strict=True
        )
    ]
