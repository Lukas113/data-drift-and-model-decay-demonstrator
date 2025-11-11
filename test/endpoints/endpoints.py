"""Testing module to test container endpoints."""

import base64
import io
import json
import os
import sys
import time
from ast import literal_eval
from urllib import error, request

from PIL import Image


def wait_for_server(url: str, timeout: int = 30, *, verbose: bool = True) -> None:
    """Wait for container REST-API to be ready.

    Args:
        url: server address
        timeout: timeout in sec
        verbose: verbose?
    """
    server_reachable = False
    for i in range(timeout):
        try:
            request.urlopen(url, timeout=1)
            if verbose:
                print("Container is reachable")
            server_reachable = True
            break
        except (error.URLError, ConnectionRefusedError):
            if verbose:
                print(f"Waiting for container... ({i + 1}/{timeout})")
            time.sleep(1)
    if not server_reachable:
        print(f"Server {url=} did not start in time", file=sys.stderr, flush=True)
        sys.exit(1)


def make_payload() -> str:
    """Creates two rnd images for container run endpoint testing.

    Assumes $INFERENCE_IMAGE_SIZE has the format "(W,H)" if set.

    Returns:
        json including two base64 encoded imgs in 'content'
    """
    w, h = literal_eval(os.environ.get("INFERENCE_IMAGE_SIZE", "(640, 480)"))
    imgs = []
    for _ in range(2):
        img = Image.effect_noise((w, h), 100)
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        imgs.append({"content": base64.b64encode(buf.getvalue()).decode("ascii")})
    return json.dumps(imgs)


def check_endpoint(
    url: str,
    path: str,
    *,
    method: str = "GET",
    data: str | None = None,
    verbose: bool = True,
) -> bool:
    """Checks `path` endpoint.

    Args:
        url: server url
        path: endpoint to check for `{url}/{path}`
        method: REST method
        data: json payload for POST request
        verbose: verbose?

    Returns:
        result whether check succeeded or not
    """
    url = f"{url}/{path}"
    success = True
    if verbose:
        print(f"Testing {url}", flush=True)
    try:
        if method == "POST":
            payload = data if data is None else data.encode("utf-8")
            req = request.Request(
                url, data=payload, headers={"Content-Type": "application/json"}
            )
            resp = request.urlopen(req)
        else:
            resp = request.urlopen(url)
        if verbose:
            print(f"✅ {path} - {resp.status}")
    except error.HTTPError as e:
        if verbose:
            print(f"❌ {path} failed: {e.code} {e.reason}")
        success = False
    except Exception as e:
        if verbose:
            print(f"❌ {path} failed: {e}")
        success = False
    return success


if __name__ == "__main__":
    server = "http://localhost:5000"
    model_url = os.environ["MODEL_URL"]
    server = f"{server}{model_url}"
    info_endpoint = f"{server}/info"
    wait_for_server(info_endpoint)
    results: list[bool] = []
    results.append(check_endpoint(server, "info"))
    results.append(check_endpoint(server, "categories"))
    results.append(check_endpoint(server, "run", method="POST", data=make_payload()))
    if not all(results):
        print("❌ One or more endpoint tests failed.", file=sys.stderr, flush=True)
        sys.exit(1)
    print("✅ All endpoint tests passed successfully.", flush=True)
