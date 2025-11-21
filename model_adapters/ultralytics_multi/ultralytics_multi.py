from __future__ import annotations

import os
import signal
from base64 import b64decode
from io import BytesIO
from typing import TYPE_CHECKING, Any

import torch
from calflops import calculate_flops
from flask import Flask, request
from PIL import Image
from pydantic import BaseModel
from ultralytics.models.yolo import YOLO

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage
    from torch import Tensor
    from ultralytics.engine.results import Results


app = Flask(__name__)
models: dict[str, YOLO] = {}
_categories_cache: dict[str, Any] = {}


class BoundingBox(BaseModel):
    x: float
    y: float
    w: float
    h: float

    @staticmethod
    def from_xywh_tensor(xywh: Tensor) -> BoundingBox:
        # convert coordinates from center to top left corner
        cx, cy, w, h = xywh
        return BoundingBox(
            x=float(cx - w / 2),
            y=float(cy - h / 2),
            w=float(w),
            h=float(h),
        )


class Category(BaseModel):
    description: str
    code: int


class DetectionResult(BaseModel):
    confidence: float
    label: Category
    bbox: BoundingBox


class ComputeInfo(BaseModel):
    flops: int
    macs: int
    params: int


class ModelInfo(BaseModel):
    longname: str
    shortname: str
    compute: ComputeInfo


def get_model(name: str) -> YOLO:
    if name not in models:
        models[name] = YOLO(f"{name}.pt")

    return models[name]


@app.route("/<string:model_name>/info")
def info(model_name: str) -> dict[str, Any]:
    model = get_model(model_name)

    # unfreeze model for calculate_flops to correctly compute param count
    for layer in model.parameters():
        layer.requires_grad = True

    flops, macs, params = calculate_flops(
        model=model,
        input_shape=(1, 3, 640, 640),
        output_as_string=False,
        print_results=False,
        print_detailed=False,
    )

    return ModelInfo(
        shortname=model_name,
        longname=f"Ultralytics {model_name}",
        compute=ComputeInfo(
            flops=flops,
            macs=macs,
            params=params,
        ),
    ).model_dump_json()


@app.route("/<string:model_name>/categories")
def categories(model_name: str) -> list[dict[str, Any]]:
    model = get_model(model_name)

    if model_name not in _categories_cache:
        results: list[Results] = model([Image.new(size=(100, 100), mode="RGB")])
        _categories_cache[model_name] = [
            Category(code=code, description=name).model_dump()
            for code, name in results[0].names.items()
        ]
    return _categories_cache[model_name]


@app.route("/<string:model_name>/run", methods=["POST"])
def run(model_name: str) -> list[list[dict[str, Any]]]:
    request_data = request.json
    assert request_data is not None

    # request body contains a batch of images
    images = [decode_image(img["content"]) for img in request_data]

    # run inference on images
    model = get_model(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    results = model(images, batch=len(images))

    # postprocess results
    return [convert_result(res) for res in results]


@app.route("/<string:model_name>/shutdown", methods=["GET", "POST"])
def shutdown(model_name: str) -> str:
    if request.method == "GET":
        return "use post request to shutdown server instance"

    if models:
        try:
            del models[model_name]
        except KeyError:
            return f"model {model_name} was not loaded"
        else:
            return f"model {model_name} deleted"
    else:
        os.kill(os.getpid(), signal.SIGINT)
        return "shutting down"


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
