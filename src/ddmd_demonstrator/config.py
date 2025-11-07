"""Data model for configuration."""

from __future__ import annotations


from dataclasses import dataclass
from typing import Any
from serde.toml import from_toml

from pathlib import Path


@dataclass
class ImageAugmentationConfig:
    """Configuration class for image augmentations."""

    name: str
    parameter: list[float] | None = None


@dataclass
class ObjectDetectionInferenceConfig:
    """Configuration for object detection inference."""

    model_urls: list[str]
    datasets: list[str]
    augmentation_configs: list[ImageAugmentationConfig]


@dataclass
class ObjectDetectionConfig:
    """Configuration for object detection."""

    dataset_configs: dict[str, Any]
    inference_config: ObjectDetectionInferenceConfig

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
