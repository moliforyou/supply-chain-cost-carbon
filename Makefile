.PHONY: setup pipeline dagster serve test lint format

# Dagster keeps run history, check results and logs under DAGSTER_HOME. It must be an
# absolute path, so it is built from this Makefile's directory. Git ignores it.
DAGSTER_HOME := $(CURDIR)/.dagster_home
DAGSTER := DAGSTER_HOME=$(DAGSTER_HOME) uv run dagster
DEFINITIONS := costcarbon.orchestration.definitions

setup:  ## Install dependencies into .venv and create .env from the template
	uv sync
	@test -f .env || cp .env.example .env

pipeline: $(DAGSTER_HOME)/dagster.yaml  ## Materialize every Dagster asset, raw data to trade-off report
	$(DAGSTER) asset materialize -m $(DEFINITIONS) --select '*'

dagster: $(DAGSTER_HOME)/dagster.yaml  ## Dagster UI and schedule daemon on http://127.0.0.1:3000
	$(DAGSTER) dev -m $(DEFINITIONS)

# Dagster's defaults, except telemetry: Dagster sends anonymous usage data unless told not
# to, and someone who clones this repo to run a demo has not opted in.
$(DAGSTER_HOME)/dagster.yaml:
	mkdir -p $(DAGSTER_HOME)
	printf 'telemetry:\n  enabled: false\n' > $@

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
