FROM ghcr.io/astral-sh/uv:python3.12-trixie-slim


COPY requirements.txt .
RUN uv venv \
    && uv pip install -r requirements.txt
COPY mask_rcnn.py .

ENTRYPOINT ["uv", "run", "flask", "--app", "mask_rcnn.py", "run", "--host", "0.0.0.0"]
