"""Definitions of task agnostic model evaluation interfaces."""

from pydantic import BaseModel


class ModelInfo(BaseModel):
    """Model info object with long and short name."""

    shortname: str
    longname: str
