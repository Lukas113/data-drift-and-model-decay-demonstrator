_default:
    @just --list


lint:
    ruff check --fix; mypy src

check: test lint

test:
    pytest

run config:
    uv run src/ddmd_demonstrator/inference/object_detection.py --config {{config}}

upgrade-database:
    alembic upgrade head

mypy:
    mypy src

run-ultralytics-minimal:
    uv run --with-requirements model_adapters/ultralytics_minimal/requirements.txt flask --app model_adapters/ultralytics_minimal/ultralytics_yolo11n run

run-ultralytics-multi:
    uv run --with-requirements model_adapters/ultralytics_multi/requirements.txt flask --app model_adapters/ultralytics_multi/ultralytics_multi run --port 5002

run-masked-rcnn:
    uv run --with-requirements model_adapters/ultralytics_minimal/requirements.txt flask --app model_adapters/mask_rcnn/mask_rcnn run --port 5001
