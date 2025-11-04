"""Demonstrator for the Data Drift and Model Decay project."""

# mypy: allow_untyped_calls
from . import _version

__version__ = _version.get_versions()["version"]
