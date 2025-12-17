"""Augmentations for images."""

from abc import abstractmethod
from collections.abc import Callable
from io import BytesIO
from typing import Any, Final, override

from PIL import Image, ImageEnhance
from PIL.Image import Image as PILImage

from ddmd_demonstrator.augmentations.common import Augmentation
from ddmd_demonstrator.registry import Registry
from ddmd_demonstrator.task.object_detection import EvaluationImage


class ImageAugmentation(Augmentation[EvaluationImage]):
    """Base class for image augmentations."""

    @abstractmethod
    def apply(self, image: PILImage) -> PILImage:
        """Apply augmentation to an image.

        The implementation of this method MUST NOT change the input image.

        Args:
            image: the image to apply the augmentation to

        Returns:
            augmented image
        """

    @override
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
    def register(  # type: ignore[override]
        self,
        identifier: str,
        *,
        parameterized: bool,
        parameter_name: str = "strength",
        **kwargs: Any,
    ) -> Callable[[type[ImageAugmentation]], type[ImageAugmentation]]:
        kwargs["parameterized"] = parameterized
        kwargs["parameter_name"] = parameter_name
        return super().register(identifier, **kwargs)

    @override
    def before_registration(
        self,
        to_be_registered: type[ImageAugmentation],
        identifier: str,
        _kwargs: dict[str, Any],
    ) -> type[ImageAugmentation]:
        to_be_registered._name = identifier
        to_be_registered._parameterized = _kwargs["parameterized"]
        to_be_registered._parameter_name = _kwargs["parameter_name"]
        return to_be_registered


augmentations: Final[ImageAugmentationRegistry] = ImageAugmentationRegistry()


@augmentations.register("Identity", parameterized=False)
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


@augmentations.register(
    "JPEG Compression", parameterized=True, parameter_name="quality"
)
class JPEGAugmentation(ImageAugmentation):
    """JPEG compression augmentation."""

    @override
    def apply(self, image: PILImage) -> PILImage:
        with BytesIO() as buffer:
            assert self.parameter is not None
            image.save(buffer, format="JPEG", quality=int(self.parameter))
            buffer.seek(0)
            return Image.open(buffer).copy()


@augmentations.register("Brightness", parameterized=True)
class BrightnessAugmentation(ImageAugmentation):
    """Brightness augmentation."""

    @override
    def apply(self, image: PILImage) -> PILImage:
        assert self.parameter is not None
        return ImageEnhance.Brightness(image).enhance(self.parameter)


@augmentations.register("Grayscale", parameterized=False)
class GrayscaleAugmentation(ImageAugmentation):
    """Grayscale augmentation."""

    @override
    def apply(self, image: PILImage) -> PILImage:
        return ImageEnhance.Color(image).enhance(0.0)


@augmentations.register("Contrast", parameterized=True)
class ContrastAugmentation(ImageAugmentation):
    """Contrast augmentation.

    A parameter of 0.0 gives a solid gray image.
    A factor of 1.0 gives the original image.
    """

    @override
    def apply(self, image: PILImage) -> PILImage:
        assert self.parameter is not None
        return ImageEnhance.Contrast(image).enhance(self.parameter)
