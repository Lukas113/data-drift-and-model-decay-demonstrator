"""Augmentations for images."""

from PIL import Image, ImageEnhance
from io import BytesIO

from abc import ABC, abstractmethod
from typing import override
from PIL.Image import Image as PILImage


class ImageAugmentation(ABC):
    """Base class for image augmentations."""

    def __init__(self, parameter: int | None = None) -> None:
        """Create a new augmentation instance."""
        super().__init__()
        self._parameter = parameter

    @property
    def parameter(self) -> float | None:
        """Get the parameter of the augmentation."""
        return self._parameter

    @abstractmethod
    @classmethod
    def supports_parameter(cls) -> bool:
        """Check if the augmentation supports a parameter."""

    @abstractmethod
    @classmethod
    def get_name(cls) -> str:
        """Get the name of the augmentation."""

    @abstractmethod
    def __call__(self, image: PILImage) -> PILImage:
        """Apply augmentation to an image.

        The implementation of this method MUST NOT change the input image.

        Args:
            image: the image to apply the augmentation to

        Returns:
            augmented image
        """


class JPEGAugmentation(ImageAugmentation):
    """JPEG compression augmentation."""

    @override
    @classmethod
    def get_name(cls) -> str:
        return "JPEG Compression"

    @override
    def __call__(self, image: PILImage) -> PILImage:
        with BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=self.parameter)
            buffer.seek(0)
            return Image.open(buffer).copy()


class BrightnessAugmentation(ImageAugmentation):
    """Brightness augmentation."""

    def __init__(self, parameter: float) -> None:
        """Create a new brightness augmentation."""
        super().__init__()
        self._param = parameter

    @override
    @classmethod
    def get_name(cls) -> str:
        return "Brightness"

    @override
    @classmethod
    def supports_parameter(cls) -> bool:
        return True

    @override
    def __call__(self, image: PILImage) -> PILImage:
        return ImageEnhance.Brightness(image).enhance(self._param)


class GrayscaleAugmentation(ImageAugmentation):
    """Grayscale augmentation."""

    @override
    @classmethod
    def get_name(cls) -> str:
        return "Grayscale"

    @override
    @classmethod
    def supports_parameter(cls) -> bool:
        return False

    @override
    def __call__(self, image: PILImage) -> PILImage:
        return ImageEnhance.Color(image).enhance(0.0)
