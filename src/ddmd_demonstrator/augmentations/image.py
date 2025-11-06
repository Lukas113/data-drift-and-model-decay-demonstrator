"""Augmentations for images."""

from PIL import Image, ImageEnhance
from io import BytesIO

from abc import ABC, abstractmethod
from typing import override
from ddmd_demonstrator.tasks import EvaluationImage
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

    @classmethod
    @abstractmethod
    def supports_parameter(cls) -> bool:
        """Check if the augmentation supports a parameter."""

    @classmethod
    @abstractmethod
    def get_name(cls) -> str:
        """Get the name of the augmentation."""

    @abstractmethod
    def apply(self, image: PILImage) -> PILImage:
        """Apply augmentation to an image.

        The implementation of this method MUST NOT change the input image.

        Args:
            image: the image to apply the augmentation to

        Returns:
            augmented image
        """

    def __call__(self, image: EvaluationImage) -> EvaluationImage:
        """Apply the augmentation to an evaluation image.

        Args:
            image: image to apply the augmentation to

        Returns:
            new evaluation image with the augmentation applied to the content
        """
        augmented = self.apply(image.decode())
        with BytesIO() as buffer:
            augmented.save(buffer, format="png")
            return image.model_copy(update={"content": buffer.getvalue()})


class IdentityAugmentation(ImageAugmentation):
    """Augmentation that does nothing."""

    @override
    @classmethod
    def get_name(cls) -> str:
        return "Identity"

    @override
    def apply(self, image: PILImage) -> PILImage:
        # not really relevant because this method is not called in __call__
        return image

    @override
    def __call__(self, image: EvaluationImage) -> EvaluationImage:
        """Apply the augmentation to an evaluation image.

        Args:
            image: image to apply the augmentation to

        Returns:
            new evaluation image with the augmentation applied to the content
        """
        return image


class JPEGAugmentation(ImageAugmentation):
    """JPEG compression augmentation."""

    @override
    @classmethod
    def get_name(cls) -> str:
        return "JPEG Compression"

    @override
    def apply(self, image: PILImage) -> PILImage:
        with BytesIO() as buffer:
            assert self.parameter is not None
            image.save(buffer, format="JPEG", quality=int(self.parameter))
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
    def apply(self, image: PILImage) -> PILImage:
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
    def apply(self, image: PILImage) -> PILImage:
        return ImageEnhance.Color(image).enhance(0.0)
