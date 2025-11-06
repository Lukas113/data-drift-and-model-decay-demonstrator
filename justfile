_default:
    @just --list


check:
    uv run ruff check --fix
    uv run pydoclint src
    uv run mypy src
    uv run pytest

run:
    uv run src/ddmd_demonstrator/main.py

mypy:
    uv run mypy src
