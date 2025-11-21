import os
import signal
from base64 import b64decode
from io import BytesIO
from typing import Any, cast

from calflops import calculate_flops
from flask import Flask, request
from PIL import Image
from PIL.Image import Image as PILImage
from torch import Tensor
from ultralytics import YOLO
from ultralytics.engine.results import Results

app = Flask(__name__)
model = YOLO("yolo11n.pt")


@app.route("/info")
def info() -> dict[str, Any]:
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

    return {
        "shortname": "YOLO11n",
        "longname": "Ultralytics YOLO11n",
        "compute": {
            "flops": flops,
            "macs": macs,
            "params": params,
        },
    }


@app.route("/categories")
def categories() -> list[dict[str, Any]]:
    results: Results = cast("Results", model([Image.new(size=(100, 100), mode="RGB")]))
    return [
        {
            "code": code,
            "description": name,
        }
        for code, name in results[0].names.items()
    ]


@app.route("/run", methods=["POST"])
def run() -> list[list[dict[str, Any]]]:
    request_data = request.json
    assert request_data is not None

    # request body contains a batch of images
    images = [decode_image(img["content"]) for img in request_data]

    # run inference on images
    results = model(images)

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


def convert_result(result: Results) -> list[dict[str, Any]]:
    assert result.boxes is not None

    return [
        {
            "label": {
                "code": (cls_int := int(cls_)),
                "description": result.names[cls_int],
            },
            "confidence": float(conf),
            "bbox": {
                ident: float(coord) for ident, coord in zip("xywh", xywh, strict=True)
            },
        }
        for conf, cls_, xywh in zip(
            result.boxes.conf, result.boxes.cls, result.boxes.xywh, strict=True
        )
    ]


def convert_bbox_center(xywh: Tensor) -> dict[str, Any]:
    """Convert bounding box from center, width and height to top, left, width, height.
    Args:
        xywh: bounding box coordinates in the form center_x, center_y, width, height

    Returns:
        converted bounding box
    """
    cx, cy, w, h = map(float, xywh)
    return {"x": cx - w / 2, "y": cy - h / 2, "w": w, "h": h}
