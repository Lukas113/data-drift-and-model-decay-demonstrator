from io import BytesIO
from typing import Literal

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from numpy.typing import NDArray
from PIL import Image

from ddmd_demonstrator.augmentations.image import IdentityAugmentation, augmentations
from ddmd_demonstrator.tasks import EvaluationImage


def test_parameter_for_non_parameterized_augmentation():
    with pytest.raises(ValueError, match="parameter"):
        augmentations["Identity"](3.0)


def test_parameter_missing_for_parameterized_augmentation():
    with pytest.raises(ValueError, match="parameter"):
        augmentations["JPEG Compression"](None)


def test_all_augmentations_in_registry_are_named() -> None:
    for aug_name in augmentations:
        name = augmentations[aug_name].get_name()
        assert isinstance(name, str)
        assert name
        assert not name.isspace()


@given(
    st.text(),
    arrays(
        shape=st.tuples(
            st.integers(min_value=1, max_value=200),
            st.integers(min_value=1, max_value=200),
            st.just(3),
        ),
        elements=st.integers(min_value=0, max_value=255),
        dtype=np.uint8,
    ),
    st.sampled_from(["jpeg", "png"]),
)
def test_identity(id: str, pixels: NDArray[np.uint8], format: Literal["jpeg", "png"]):
    with BytesIO() as buffer:
        img = Image.fromarray(pixels)
        img.save(buffer, format=format)
        image = EvaluationImage(id=id, content=buffer.getvalue())
        assert image == IdentityAugmentation(None)(image)


@given(
    st.text(),
)
def test_id_does_not_change(id: str):
    with BytesIO() as buffer:
        img = Image.new(size=(200, 100), mode="RGB")
        img.save(buffer, format="jpeg")
        image = EvaluationImage(id=id, content=buffer.getvalue())

        augmentations_without_params = [
            aug
            for aug_name in augmentations
            if not (aug := augmentations[aug_name]).is_parameterized()
        ]

        assert augmentations_without_params, (
            "there must be at least one augmentation without parameter"
        )

        for aug_cls in augmentations_without_params:
            assert image.id == aug_cls(None)(image).id
