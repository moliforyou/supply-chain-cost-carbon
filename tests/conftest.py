import os

# Two Ray switches, set before any test module imports Ray. Ray reads the first when it
# is imported. Without it, `uv run pytest` would start Ray's workers from a copy of the
# repo with a venv of its own (see the Makefile's `serve` target), and the app would
# refuse to start. Ray reads the second when it starts, and it keeps a test run from
# sending Ray's usage data.
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
os.environ.setdefault("RAY_USAGE_STATS_ENABLED", "0")
