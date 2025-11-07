_default:
    @just --list


lint:
    uv run ruff check --fix
    uv run mypy src

check: test lint

test:
    uv run pytest

run:
    uv run src/ddmd_demonstrator/inference/object_detection.py

mypy:
    uv run mypy src

run-ultralytics-minimal:
    uv run --with-requirements model_adapters/ultralytics_minimal/requirements.txt flask --app model_adapters/ultralytics_minimal/ultralytics_yolo11n run 

run-ultralytics-multi:
    uv run --with-requirements model_adapters/ultralytics_multi/requirements.txt flask --app model_adapters/ultralytics_multi/ultralytics_multi run 
