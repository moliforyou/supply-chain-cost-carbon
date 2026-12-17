"""Serving: a Ray Serve HTTP API over the pipeline's saved artifacts.

GET /health, POST /forecast and POST /plan, with Pydantic request and response models.
`service.py` is the plain core. It loads the files the pipeline wrote and answers each
endpoint as a method, with no Ray or FastAPI import. `app.py` is the Ray Serve shell
that `make serve` runs. Serving never trains and never writes: /forecast returns the
forecast the pipeline saved, and /plan re-solves the saved network at the requested
carbon price.
"""
