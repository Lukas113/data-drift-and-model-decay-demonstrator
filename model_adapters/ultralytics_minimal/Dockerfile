FROM ghcr.io/astral-sh/uv:python3.12-trixie-slim


COPY requirements.txt .
COPY overrides.txt .
RUN uv venv \
    && uv pip install -r requirements.txt --overrides overrides.txt
COPY ultralytics_yolo11n.py .

ENTRYPOINT ["uv", "run", "flask", "--app", "/ultralytics_yolo11n", "run", "--host", "0.0.0.0"]
