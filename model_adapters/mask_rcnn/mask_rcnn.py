import os
import signal
from base64 import b64decode
from io import BytesIO
from typing import Any

import torch
from flask import Flask, request
from PIL import Image
from PIL.Image import Image as PILImage
from torch import Tensor
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_V2_Weights,
    maskrcnn_resnet50_fpn_v2,
)

app = Flask(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
preprocess = weights.transforms()
model = maskrcnn_resnet50_fpn_v2(weights=weights).eval().to(device=device)
categories_torch = weights.meta["categories"]
categories_ignore = ["N/A", "__background__"]
categories_mapper: dict[int, dict[str, Any]] = dict(
    zip(range(len(categories_torch)), categories_torch, strict=True)
)
categories_filtered_list = [
    cat for cat in categories_torch if cat not in categories_ignore
]
categories_filtered = dict(
    zip(categories_filtered_list, range(len(categories_filtered_list)), strict=True)
)


@app.route("/info")
def info() -> dict[str, str]:
    return {"shortname": "maskrcnn", "longname": "maskrcnn_resnet50_fpn_v2"}


@app.route("/categories")
def categories() -> list[dict[str, Any]]:
    return [
        {
            "code": code,
            "description": name,
        }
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
        {
            "label": {
                "code": categories_filtered[categories_mapper[int(torch_cls)]],
                "description": categories_mapper[int(torch_cls)],
            },
            "confidence": float(conf),
            "bbox": convert_bbox(box),
        }
        for conf, torch_cls, box in zip(
            result["scores"], result["labels"], result["boxes"], strict=True
        )
    ]


def convert_bbox(box: Tensor) -> dict[str, Any]:
    """Convert bounding box to top, left, width, height.
    Args:
        box: Tensor of size (N, 4) containing bounding boxes.
            The format is (xmin, ymin, xmax, ymax)

    Returns:
        converted bounding box
    """
    xmin, ymin, xmax, ymax = map(float, box)
    return {"x": xmin, "y": ymin, "w": xmax - xmin, "h": ymax - ymin}
