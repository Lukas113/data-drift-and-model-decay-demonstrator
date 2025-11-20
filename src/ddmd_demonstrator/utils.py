"""Module containing utility functions."""

from base64 import b64decode, b64encode
from collections.abc import Callable, Iterable
from itertools import groupby
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import sys

    if "sphinx" not in sys.modules:
        from _typeshed import SupportsRichComparison
    else:
        # mypy workaround to define SupportsRichComparison for sphinx typing
        globals()["SupportsRichComparison"] = Any


def encode_base64(data: bytes) -> str:
    """Encode a bytes object as base64 string.

    Args:
        data: data as bytes object

    Returns:
        data as base64 string
    """
    return b64encode(data).decode("ascii")


def decode_base64(data: str) -> bytes:
    """Decode a base64 string object as bytes.

    Args:
        data: data as base64 string

    Returns:
        data as bytes object
    """
    return b64decode(data.encode("ascii"))


def validate_non_negative[T: (int, float)](value: T) -> T:
    """Check if a value is not negative.

    Args:
        value: the value to check

    Returns:
        The checked value

    Raises:
        ValueError: if the check failed
    """
    if value >= 0:
        return value

    else:
        msg = f"Value must be non-negative but was {value}"
        raise ValueError(msg)


def sort_and_groupby[T, T_key: SupportsRichComparison](
    iterable: Iterable[T], key: Callable[[T], T_key]
) -> dict[T_key, list[T]]:
    """Combination of sorted and groupby with the same key.

    Returns:
        grouper object (see itertools.groupby)
    """
    return {
        key: list(values) for key, values in groupby(sorted(iterable, key=key), key=key)
    }


def assert_not_none[T](value: T | None, /) -> T:
    """Assert the given value is not None.

    Args:
        value: the value to check

    Returns:
        value if value is not `None`.
    """
    assert value is not None
    return value
