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
from torch import Tensor
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_V2_Weights,
    maskrcnn_resnet50_fpn_v2,
)

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage

app = Flask(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
preprocess = weights.transforms()
model = maskrcnn_resnet50_fpn_v2(weights=weights).eval().to(device=device)
categories_torch = weights.meta["categories"]
categories_ignore = ["N/A", "__background__"]
categories_mapper: dict[int, str] = dict(
    zip(range(len(categories_torch)), categories_torch, strict=True)
)
categories_filtered_list = [
    cat for cat in categories_torch if cat not in categories_ignore
]
categories_filtered = dict(
    zip(categories_filtered_list, range(len(categories_filtered_list)), strict=True)
)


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


@app.route("/info")
def info() -> dict[str, Any]:
    flops, macs, params = calculate_flops(
        model=model,
        input_shape=(1, 3, 640, 640),
        output_as_string=False,
        print_results=False,
        print_detailed=False,
    )

    return ModelInfo(
        shortname="maskrcnn",
        longname="maskrcnn_resnet50_fpn_v2",
        compute=ComputeInfo(flops=flops, macs=macs, params=params),
    ).model_dump()


@app.route("/categories")
def categories() -> list[dict[str, Any]]:
    return [
        Category(
            code=code,
            description=name,
        ).model_dump()
        for name, code in categories_filtered.items()
    ]


@app.route("/run", methods=["POST"])
def run() -> list[list[dict[str, Any]]]:
    request_data = request.json
    assert request_data is not None

    # request body contains a batch of images
    images: list[Tensor] = [
        preprocess(decode_image(img["content"])) for img in request_data
    ]

    # run inference on images
    results: list[dict[str, Any]] = []
    with torch.no_grad():
        for img in images:  # img per img to allow differently shaped images
            out = model(img.unsqueeze(0).to(device=device))[0]
            results.append(out)

    # postprocess results
    return [convert_result(res) for res in results]


@app.route("/shutdown", methods=["GET", "POST"])
def shutdown() -> str:
    if request.method == "GET":
        return "use post request to shutdown server instance"

    os.kill(os.getpid(), signal.SIGINT)
    return "shutting down"


def decode_image(base64_data: str) -> PILImage:
    data = b64decode(base64_data.encode("ascii"))
    with BytesIO(data) as buffer:
        return Image.open(buffer).copy()


def convert_result(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        DetectionResult(
            label=Category(
                code=categories_filtered[categories_mapper[int(torch_cls)]],
                description=categories_mapper[int(torch_cls)],
            ),
            confidence=float(conf),
            bbox=convert_bbox(box),
        ).model_dump()
        for conf, torch_cls, box in zip(
            result["scores"], result["labels"], result["boxes"], strict=True
        )
    ]


def convert_bbox(box: Tensor) -> BoundingBox:
    """Convert bounding box to top, left, width, height.
    Args:
        box: Tensor of size (N, 4) containing bounding boxes.
            The format is (xmin, ymin, xmax, ymax)

    Returns:
        converted bounding box
    """
    xmin, ymin, xmax, ymax = map(float, box)
    return BoundingBox(x=xmin, y=ymin, w=xmax - xmin, h=ymax - ymin)
