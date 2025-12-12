"""Augmentations for images."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from io import BytesIO
from typing import Any, Final, override

from PIL import Image, ImageEnhance
from PIL.Image import Image as PILImage

from ddmd_demonstrator.registry import Registry
from ddmd_demonstrator.task.object_detection import EvaluationImage


class ImageAugmentation(ABC):
    """Base class for image augmentations."""

    _name: str
    _parameterized: bool
    _parameter_name: str

    def __init__(self, parameter: float | None = None) -> None:
        """Create a new augmentation instance.

        Raises:
            ValueError: if a parameter is provided but the augmentation does not
                        support parameters or vice versa

        """
        super().__init__()

        if self.is_parameterized() and parameter is None:
            msg = f"augmentation `{
                self._name
            }` is parameterized but no parameter is provided"
            raise ValueError(msg)

        if not self.is_parameterized() and parameter is not None:
            msg = f"augmentation `{
                self._name
            }` is not parameterized but a parameter is provided"
            raise ValueError(msg)

        self._parameter = parameter

    @property
    def parameter_name(self) -> str:
        """Get the name of the parameter of the augmentation."""
        return self._parameter_name

    @property
    def parameter(self) -> float | None:
        """Get the parameter of the augmentation."""
        return self._parameter

    @classmethod
    def is_parameterized(cls) -> bool:
        """Check if the augmentation supports a parameter.

        Returns:
            True if a parameter is supported
        """
        return cls._parameterized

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

    def __str__(self) -> str:
        return (
            f"{self.get_name()} ({self.parameter_name}={self.parameter})"
            if self.parameter is not None
            else self.get_name()
        )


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
