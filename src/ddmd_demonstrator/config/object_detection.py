"""Data model for object detection configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from serde.toml import from_toml


@dataclass
class ImageAugmentationConfig:
    """Configuration class for image augmentations."""

    name: str
    parameter: list[float] | None = None


@dataclass
class ModelConfig:
    """Configuration for object detection model."""

    url: str
    batchsize: int


@dataclass
class ObjectDetectionInferenceConfig:
    """Configuration for object detection inference."""

    model_configs: list[ModelConfig]
    datasets: list[str]
    augmentation_configs: list[ImageAugmentationConfig]
    sample_image_count: int = 10


@dataclass
class CategoryMapperConfig:
    """Configuration for dataset mappers."""

    dataset_matches: str
    model_matches: str
    mapper_name: str


@dataclass
class ObjectDetectionConfig:
    """Configuration for object detection."""

    dataset_configs: dict[str, Any]
    inference_config: ObjectDetectionInferenceConfig
    mapper_configs: list[CategoryMapperConfig]

    @staticmethod
    def load(filepath: Path | str) -> ObjectDetectionConfig:
        """Load a configuration file.

        Args:
            filepath: path to config file

        Returns:
            parsed configuration object
        """
        filepath = Path(filepath)
        return from_toml(ObjectDetectionConfig, filepath.read_text(encoding="utf-8"))
