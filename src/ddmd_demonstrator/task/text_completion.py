"""Definitions of text completion model evaluation interfaces."""

from functools import cache
from typing import Protocol

import httpx
from more_itertools import first, last
from pydantic import BaseModel

from ddmd_demonstrator.task.common import ModelInfo


class Sample(BaseModel):
    """Class to store text sample with an ID."""

    id: str
    text: str


class Token(BaseModel):
    """Class to hold a token as an int and str representation."""

    token: int
    token_str: str


class TokenPrediction(BaseModel):
    """Class to store token prediction results."""

    predictions: dict[str, float]


@cache
def _detokenize(url: str, model: str, token: int) -> Token:
    # Helper function to allow caching without potential memory leaks
    # caching is helpful because we call detokenize for each token and tokens tend to
    # appear multiple times.
    response = httpx.post(
        url=f"{url}/detokenize",
        json={
            "model": model,
            "tokens": [token],
        },
        timeout=None,
    )
    response.raise_for_status()
    data = response.json()
    return Token(token=token, token_str=data["prompt"])


class _ModelProtocol(Protocol):
    def get_modelinfo(self) -> ModelInfo: ...
    def tokenize(self, text: str) -> list[Token]: ...
    def detokenize(self, token: int) -> Token: ...

    def predict_next_token(
        self,
        text: str,
        k: int,
    ) -> TokenPrediction: ...


class Model:
    """REST client for model evaluation."""

    def __init__(self, url: str, model: str) -> None:
        """Create a new client.

        Args:
            url: base url of the model
            model: exact name of the model as required by the API
        """
        super().__init__()
        self.url = url.rstrip("/")
        self.model = model

    def get_modelinfo(self) -> ModelInfo:
        """Request model information.

        Returns:
            model info
        """
        return ModelInfo(
            longname=self.model,
            shortname=first(
                last(
                    self.model.split("/"),
                ).split("-")
            ),
        )

    def tokenize(self, text: str) -> list[Token]:
        """Convert a sentence to tokens.

        Args:
            text: text sample to tokenize

        Returns:
            list of tokens
        """
        response = httpx.post(
            url=f"{self.url}/tokenize",
            json={
                "model": self.model,
                "prompt": text,
                "add_special_tokens": False,
            },
        )
        response.raise_for_status()
        data = response.json()

        # because of an encoding bug in the vLLM tokenize endpoint
        # we can not use the "return_token_strs" argument to include the string tokens
        # and use the detokenize endpoint instead. Because we need
        # to know the token borders we also need to call detokenize
        # separately for each token
        return [self.detokenize(t) for t in data["tokens"]]

    def detokenize(self, token: int) -> Token:
        """Convert a token to the corresponding string.

        Args:
            token: int token to be detokenized

        Returns:
            token object
        """
        return _detokenize(self.url, self.model, token)

    def predict_next_token(
        self,
        text: str,
        k: int = 5,
    ) -> TokenPrediction:
        """Run inference for a text sample.

        Args:
            text: text sample (should ideally contain more than one token)
            k: number of token choices to output

        Returns:
            completion result
        """
        response = httpx.post(
            url=f"{self.url}/v1/completions",
            json={
                "model": self.model,
                "prompt": text,
                "max_tokens": 1,
                "logprobs": k,
            },
            timeout=None,
        )
        choice = response.json()["choices"][0]
        preds = choice["logprobs"]["top_logprobs"][0]

        return TokenPrediction(
            predictions=dict(
                sorted(preds.items(), key=lambda t: t[1], reverse=True)[:k]
            )
        )
