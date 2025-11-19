FROM ghcr.io/astral-sh/uv:python3.12-trixie-slim


COPY requirements.txt .
COPY overrides.txt .
COPY ultralytics_multi.py .
RUN uv pip install --system -r requirements.txt --overrides overrides.txt

ENTRYPOINT ["flask", "--app", "/ultralytics_multi", "run", "--host", "0.0.0.0"]
