"""Abstract implementation of a function/class registry."""

from collections.abc import Callable, Iterator, Mapping
from typing import Any


class Registry[T](Mapping[str, T]):
    """Registy class to register all implementations for a function."""

    def __init__(self) -> None:
        """Create a new registry."""
        super().__init__()
        self._registered: dict[str, T] = {}

    def register(self, identifier: str, **kwargs: Any) -> Callable[[T], T]:
        """Register a new class.

        Args:
            identifier: string to identify the class in the registry
            kwargs: additional arguments for the registration

        Returns:
            registered and potentially transformed class or method
        """

        def f(decorated_cls: T) -> T:
            if identifier in self._registered:
                msg = f"identifiers must be unique but `{identifier}` is already used"
                raise ValueError(msg)

            self._registered[identifier] = self.before_registration(
                decorated_cls, identifier, kwargs
            )
            return decorated_cls

        return f

    def before_registration(
        self, to_be_registered: T, _identifier: str, _kwargs: dict[str, Any]
    ) -> T:
        """Transformation applied before registration.

        Args:
            to_be_registered: class or method to be registered
            _identifier: identifier for the class or method
            _kwargs: dictionary of keyword arguments passed to the `register` method

        Returns:
            transformed class or method
        """
        return to_be_registered

    def __len__(self) -> int:
        return len(self._registered)

    def __iter__(self) -> Iterator[str]:
        return iter(self._registered)

    def __getitem__(self, index: str) -> T:
        return self._registered[index]
