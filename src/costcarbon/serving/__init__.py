"""Serving: a Ray Serve HTTP API over the pipeline's saved artifacts.

GET /health, POST /forecast and POST /plan, with Pydantic request and response models.
The API loads models and data that the pipeline already wrote and never retrains, so a
request costs milliseconds and returns the same answer the pipeline reported.
"""
