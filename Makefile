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

# Two Ray switches, both read when Ray is imported, before `serve run` imports the app,
# so they live here and not in code. Ray sends anonymous usage data unless told not to,
# and someone who clones this repo to run a demo has not opted in. And under `uv run`,
# Ray starts workers from a copy of the repo in /tmp/ray with a .venv of their own. The
# copy leaves out every git-ignored path, so it has no data/, and its .venv takes 1 GB
# and about 8 s more to start. Off, workers use this checkout and this .venv.
serve:  ## Start the Ray Serve API on http://127.0.0.1:8000
	RAY_USAGE_STATS_ENABLED=0 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run serve run costcarbon.serving.app:app

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .
