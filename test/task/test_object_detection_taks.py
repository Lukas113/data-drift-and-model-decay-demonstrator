import pytest
from pydantic import ValidationError

from ddmd_demonstrator.task.object_detection import (
    BoundingBox,
    Category,
    ObjectDetectionResult,
)


def test_invalid_detection_result():
    with pytest.raises(ValidationError, match="validation"):
        ObjectDetectionResult(
            confidence=-1.0,
            label=Category(code=13, description="Test"),
            bbox=BoundingBox(x=10, y=20, w=30, h=40),
        )


def test_valid_detection_result():
    ObjectDetectionResult(
        confidence=1.0,
        label=Category(code=13, description="Test"),
        bbox=BoundingBox(x=10, y=20, w=30, h=40),
    )
