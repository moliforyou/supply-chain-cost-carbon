.PHONY: setup pipeline serve test lint format

setup:  ## Install dependencies into .venv and create .env from the template
	uv sync
	@test -f .env || cp .env.example .env

pipeline:  ## Materialize every Dagster asset, raw data to trade-off report
	@echo "Not wired yet: the Dagster stage adds this." && exit 1

serve:  ## Start the Ray Serve API on http://127.0.0.1:8000
	@echo "Not wired yet: the Ray Serve stage adds this." && exit 1

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .
