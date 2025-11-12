"""Module containing utility functions."""

from base64 import b64decode, b64encode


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
