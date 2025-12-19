"""Augmentations for texts."""

import random
from collections.abc import Callable
from typing import Any, Final, override

from ddmd_demonstrator.augmentations.common import Augmentation as BaseAugmentation
from ddmd_demonstrator.registry import Registry


class Augmentation(BaseAugmentation[str]):
    """Base class for text augmentations."""


class AugmentationRegistry(Registry[type[Augmentation]]):
    """Registry for text augmentations."""

    @override
    def register(  # type: ignore[override]
        self,
        identifier: str,
        *,
        parameterized: bool,
        parameter_name: str = "strength",
        **kwargs: Any,
    ) -> Callable[[type[Augmentation]], type[Augmentation]]:
        kwargs["parameterized"] = parameterized
        kwargs["parameter_name"] = parameter_name
        return super().register(identifier, **kwargs)

    @override
    def before_registration(
        self,
        to_be_registered: type[Augmentation],
        identifier: str,
        _kwargs: dict[str, Any],
    ) -> type[Augmentation]:
        to_be_registered._name = identifier
        to_be_registered._parameterized = _kwargs["parameterized"]
        to_be_registered._parameter_name = _kwargs["parameter_name"]
        return to_be_registered


augmentations: Final[AugmentationRegistry] = AugmentationRegistry()


@augmentations.register("Identity", parameterized=False)
class IdentityAugmentation(Augmentation):
    """Augmentation that does nothing."""

    @override
    def __call__(self, sample: str) -> str:
        return sample


@augmentations.register("Missing Character Errors", parameterized=True)
class MissingCharactersAugmentation(Augmentation):
    """Augmentation deleting some letters."""

    @override
    def __call__(self, sample: str) -> str:
        assert self.parameter is not None

        # use the sample as the seed to ensure reproduceability
        # (at least on the same machine)
        random.seed(sample)

        words = sample.split()
        for _ in range(int(self.parameter)):
            i = random.randint(0, len(words) - 1)
            w = words[i]

            if len(w) < 2:
                continue

            j = random.randint(0, len(w) - 2)
            if w[j].isalpha() and w[j + 1].isalpha():
                missspelled = w[:j] + w[j + 1] + w[j] + w[j + 2 :]
                words[i] = missspelled

        return " ".join(words)


@augmentations.register("Transposition Errors", parameterized=True)
class TranspositionAugmentation(Augmentation):
    """Augmentation swapping pairs of consecutive letters."""

    @override
    def __call__(self, sample: str) -> str:
        assert self.parameter is not None

        # use the sample as the seed to ensure reproduceability
        # (at least on the same machine)
        random.seed(sample)

        words = sample.split()
        for _ in range(int(self.parameter)):
            i = random.randint(0, len(words) - 1)
            w = words[i]

            if len(w) < 2:
                continue

            j = random.randint(0, len(w) - 2)
            if w[j].isalpha() and w[j + 1].isalpha():
                missspelled = w[:j] + w[j + 1] + w[j] + w[j + 2 :]
                words[i] = missspelled

        return " ".join(words)
