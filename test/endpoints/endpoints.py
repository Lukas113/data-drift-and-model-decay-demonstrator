"""Testing module to test container endpoints."""

import base64
import io
import json
import os
import sys
import time
from ast import literal_eval
from collections.abc import Callable
from json import JSONDecodeError
from typing import Any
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
    if verbose:
        print(f"Check {url=}")
    for i in range(timeout):
        try:
            _ = request.urlopen(url, timeout=1)
            if verbose:
                print("Container is reachable")
            server_reachable = True
            break
        except (
            error.URLError,
            ConnectionRefusedError,
            TimeoutError,
            ConnectionResetError,
        ):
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


def check_endpoint_payload(endpoint: str) -> Callable[[str], tuple[bool, str]]:
    """Get check function of endpoint `path`.

    The returned check-function assumes a `str` which is json-decodable.

    Args:
        endpoint: check-function selector.

    Returns:
        Check function.
    """
    success_msg = f"✅ content of {endpoint=} successfully checked"
    err_msg = "❌ unexpected content received {received} from endpoint {endpoint}"

    def json_decode(received: str) -> tuple[dict[str, Any] | list[Any] | None, str]:
        try:
            json_received = json.loads(received)
        except JSONDecodeError:
            return None, f"❌ {received=} content of {endpoint=} is not json-decodable."
        return json_received, f"✅ content of {endpoint=} successfully json-decoded"

    match endpoint.split("/")[-1]:
        case "info":

            def check_info(received: str) -> tuple[bool, str]:
                content, info = json_decode(received)
                if content is None:
                    return False, info
                if not isinstance(content, dict):
                    return False, err_msg.format(received=received, endpoint=endpoint)
                if all(k in content for k in ["longname", "shortname"]):
                    return True, success_msg
                else:
                    return False, err_msg.format(received=received, endpoint=endpoint)

            return check_info
        case "categories":

            def check_cat(received: str) -> tuple[bool, str]:
                content, info = json_decode(received)
                if content is None:
                    return False, info
                if not isinstance(content, list):
                    return False, err_msg.format(received=received, endpoint=endpoint)
                first_element = content[0]
                if isinstance(first_element, dict) and all(
                    k in first_element for k in ["code", "description"]
                ):
                    return True, success_msg
                else:
                    return False, err_msg.format(received=received, endpoint=endpoint)

            return check_cat
        case "run":

            def check_run(received: str) -> tuple[bool, str]:
                content, info = json_decode(received)
                if content is None:
                    return False, info
                if isinstance(content, list) and all(
                    isinstance(sc, list) for sc in content
                ):
                    return True, success_msg
                else:
                    return False, err_msg.format(received=received, endpoint=endpoint)

            return check_run
        case _:
            raise NotImplementedError()


def check_endpoint(
    endpoint: str,
    *,
    method: str = "GET",
    data: str | None = None,
    verbose: bool = True,
) -> bool:
    """Checks `path` endpoint.

    Args:
        endpoint: endpoint to check.
        method: REST method
        data: json payload for POST request
        verbose: verbose?

    Returns:
        result whether check succeeded or not
    """
    check_fun = check_endpoint_payload(endpoint=endpoint)
    success = False
    msg = ""
    if verbose:
        print(f"Testing {endpoint}", flush=True)
    try:
        if method == "POST":
            payload = data if data is None else data.encode("utf-8")
            req = request.Request(
                endpoint, data=payload, headers={"Content-Type": "application/json"}
            )
            resp = request.urlopen(req)
        else:
            resp = request.urlopen(endpoint)
        if resp.status == 200:
            received = resp.read().decode("utf-8")
            success, msg = check_fun(received)
        else:
            msg = f"❌ {endpoint} failed: {resp.status=}"
    except error.HTTPError as e:
        msg = f"❌ {endpoint} failed: {e.code} {e.reason}"
    except Exception as e:
        msg = f"❌ {endpoint} failed: {e}"
    if verbose:
        print(msg)
    return success


def main() -> None:
    server = "http://localhost:5000"
    model_url = os.environ["MODEL_URL"]
    server = f"{server}{model_url}"
    info_endpoint = f"{server}/info"
    wait_for_server(info_endpoint)
    results: list[bool] = []
    results.append(check_endpoint(info_endpoint))
    results.append(check_endpoint(f"{server}/categories"))
    results.append(check_endpoint(f"{server}/run", method="POST", data=make_payload()))
    if not all(results):
        print("❌ One or more endpoint tests failed.", file=sys.stderr, flush=True)
        sys.exit(1)
    print("✅ All endpoint tests passed successfully.", flush=True)


if __name__ == "__main__":
    main()
