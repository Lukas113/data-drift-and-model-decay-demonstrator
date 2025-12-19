"""Data model for text completion configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from serde.toml import from_toml


@dataclass
class AugmentationConfig:
    """Configuration class for text augmentations."""

    name: str
    parameter: list[float] | None = None


@dataclass
class ModelConfig:
    """Configuration for text completion model."""

    url: str
    model: str


@dataclass
class InferenceConfig:
    """Configuration for text completion inference."""

    model_configs: list[ModelConfig]
    datasets: list[str]
    augmentation_configs: list[AugmentationConfig]
    k: int = 5


@dataclass
class TextCompletionConfig:
    """Configuration for text completion."""

    dataset_configs: dict[str, Any]
    inference_config: InferenceConfig

    @staticmethod
    def load(filepath: Path | str) -> TextCompletionConfig:
        """Load a configuration file.

        Args:
            filepath: path to config file

        Returns:
            parsed configuration object
        """
        filepath = Path(filepath)
        return from_toml(TextCompletionConfig, filepath.read_text(encoding="utf-8"))
