import hypothesis.strategies as st
import pytest
from hypothesis import given

from ddmd_demonstrator.utils import decode_base64, encode_base64, validate_non_negative


@given(st.binary())
def test_base64_roundtrip(data: bytes):
    encoded = encode_base64(data)
    assert isinstance(encoded, str)
    decoded = decode_base64(encoded)
    assert decoded == data


@given(st.integers())
def test_validate_non_negative_int(x: int):
    if x >= 0:
        assert validate_non_negative(x) == x

    else:
        with pytest.raises(ValueError, match="non-negative"):
            validate_non_negative(x)


@given(st.floats())
def test_validate_non_negative_float(x: float):
    if x >= 0:
        assert validate_non_negative(x) == x

    else:
        with pytest.raises(ValueError, match="non-negative"):
            validate_non_negative(x)
