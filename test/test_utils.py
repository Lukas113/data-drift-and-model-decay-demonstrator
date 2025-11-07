import hypothesis.strategies as st
from hypothesis import given

from ddmd_demonstrator.utils import decode_base64, encode_base64


@given(st.binary())
def test_base64_roundtrip(data: bytes):
    encoded = encode_base64(data)
    assert isinstance(encoded, str)
    decoded = decode_base64(encoded)
    assert decoded == data
