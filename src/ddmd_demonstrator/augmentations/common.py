"""Common classes for augmentations for different tasks."""

from abc import ABC, abstractmethod


class Augmentation[T](ABC):
    """Base class for augmentations."""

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
    def __call__(self, sample: T) -> T:
        """Apply the augmentation to a sample.

        Args:
            sample: sample to apply the augmentation to

        Returns:
            new sample with the augmentation applied
        """

    def __str__(self) -> str:
        return (
            f"{self.get_name()} ({self.parameter_name}={self.parameter})"
            if self.parameter is not None
            else self.get_name()
        )
