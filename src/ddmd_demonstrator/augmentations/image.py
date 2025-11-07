"""Augmentations for images."""

from PIL import Image, ImageEnhance
from ddmd_demonstrator.registry import Registry
from typing import Any
from io import BytesIO
from typing import Final

from abc import ABC, abstractmethod
from typing import override
from ddmd_demonstrator.tasks import EvaluationImage
from PIL.Image import Image as PILImage


class ImageAugmentation(ABC):
    """Base class for image augmentations."""

    _name: str

    def __init__(self, parameter: float | None = None) -> None:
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
    def get_name(cls) -> str:
        """Get the name of the augmentation.

        Returns:
            name of the augmentation
        """
        return cls._name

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


class ImageAugmentationRegistry(Registry[type[ImageAugmentation]]):
    """Registry for image augmentations."""

    @override
    def before_registration(
        self,
        to_be_registered: type[ImageAugmentation],
        identifier: str,
        _kwargs: dict[str, Any],
    ) -> type[ImageAugmentation]:
        to_be_registered._name = identifier
        return to_be_registered


augmentations: Final[ImageAugmentationRegistry] = ImageAugmentationRegistry()


@augmentations.register("Identity")
class IdentityAugmentation(ImageAugmentation):
    """Augmentation that does nothing."""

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


@augmentations.register("JPEG Compression")
class JPEGAugmentation(ImageAugmentation):
    """JPEG compression augmentation."""

    @override
    def apply(self, image: PILImage) -> PILImage:
        with BytesIO() as buffer:
            assert self.parameter is not None
            image.save(buffer, format="JPEG", quality=int(self.parameter))
            buffer.seek(0)
            return Image.open(buffer).copy()


@augmentations.register("Brightness")
class BrightnessAugmentation(ImageAugmentation):
    """Brightness augmentation."""

    def __init__(self, parameter: float) -> None:
        """Create a new brightness augmentation."""
        super().__init__()
        self._param = parameter

    @override
    @classmethod
    def supports_parameter(cls) -> bool:
        return True

    @override
    def apply(self, image: PILImage) -> PILImage:
        return ImageEnhance.Brightness(image).enhance(self._param)


@augmentations.register("Grayscale")
class GrayscaleAugmentation(ImageAugmentation):
    """Grayscale augmentation."""

    @override
    @classmethod
    def supports_parameter(cls) -> bool:
        return False

    @override
    def apply(self, image: PILImage) -> PILImage:
        return ImageEnhance.Color(image).enhance(0.0)
