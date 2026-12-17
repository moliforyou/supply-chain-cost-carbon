"""The HTTP API: one Ray Serve deployment with a FastAPI ingress over `service.Service`.

Where it sits: the shell of the serving stage. `make serve` runs
`serve run costcarbon.serving.app:app`, which imports this module, starts a local Ray
cluster and serves on http://127.0.0.1:8000, with Ray's dashboard (replicas, logs,
requests) on http://127.0.0.1:8265. In: the pipeline's files, loaded by
`Service.load`. Out: JSON. Each route calls one `Service` method and turns its domain
errors into HTTP statuses. An unknown series is 404, and a horizon past the backtest is
422. FastAPI checks each request body against its Pydantic model first, also 422.

What Ray Serve adds over uvicorn. Uvicorn runs one FastAPI app in one process. Ray
Serve runs the app as a deployment: a class whose instances, called replicas, are Ray
actors (processes) that a controller starts, health-checks and restarts. An HTTP proxy
in front of them spreads requests across replicas. That buys:
- replicas: `num_replicas=4` runs four copies, on one machine or across a cluster;
- autoscaling: the replica count follows the request queue, between set bounds;
- composition: a deployment calls another through a handle, a method call that Ray
  routes, so each stage of a model pipeline scales on its own;
- rolling updates: a redeploy replaces replicas a few at a time.
One laptop replica needs none of it. A planning API under real load would, and the code
that asks for it is this one file.

One deployment, not two. /plan is the CPU-heavy route. Over HTTP it takes 68 to 97 ms
(median, at 400 and 0 USD/t), almost all of it in CBC, and /forecast takes 2.2 ms. If
plan traffic grew, /plan would move to a deployment of its own, called from this one
through a handle. It could then scale its replicas and CPUs alone while forecasts stay
on one cheap replica. Until then a second deployment only adds a hop.

Routes are `def`, not `async def`. FastAPI runs a `def` route on a worker thread, so a
solve in progress leaves the event loop free to answer other requests. An `async def`
route runs on the event loop itself, and every request on the replica would wait for
the solve. Measured on one replica, with /plan solving back to back for 5 s: /health
took 1.8 ms median and 7.8 ms p95 (551 calls), against 1.4 ms idle. The same app with
an `async def` /plan took 63 ms median and 98 ms p95, the length of a solve.

Load once. Each replica loads the files in `__init__` and keeps them. A new pipeline
run reaches the API when replicas restart: stop and rerun `make serve`, or redeploy the
app to a running cluster, which Ray Serve rolls out replica by replica. Reloading per
request, or on a file change, is not worth it. `storage` replaces each file atomically,
so no reader sees half a file, but the pipeline writes its files one after another. A
reload between two writes could pair a new forecaster with an old network. A restart
after the run loads files from one run.

Settings come from the driver. `app` binds `get_settings()` in the process that runs
`serve run`, and Ray sends that object to each replica. Tests bind a `Settings` that
points at a temp dir instead.

Ray's copy of the repo. Under `uv run`, Ray 2.61 starts replicas from a copy of the repo
in /tmp/ray, with a venv of its own. The copy leaves out every git-ignored path, and
with it all of data/, the committed emission factors included. `make serve` turns the
copy off (see the Makefile). A hand-typed `uv run serve run` without that switch gets
the copy, which Ray records as the replica's `working_dir` runtime env. So a replica
checks for one at startup and stops with a message that names the fix, instead of
failing later on a path under /tmp/ray.
"""

import ray
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from ray import serve

from costcarbon.config import Settings, get_settings
from costcarbon.forecasting.forecaster import UnknownSeriesError
from costcarbon.serving.service import (
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    HorizonTooLongError,
    PlanRequest,
    PlanResponse,
    Service,
)

api = FastAPI(
    title="supply-chain-cost-carbon",
    description=(
        "Demand forecasts for 150 M5 store-item series, and cost- and carbon-aware plans "
        "for a synthetic distribution network, from the pipeline's saved files."
    ),
)


@serve.deployment
@serve.ingress(api)
class CostCarbonApi:
    def __init__(self, settings: Settings) -> None:
        if ray.get_runtime_context().runtime_env.working_dir():
            raise RuntimeError(
                "this replica runs from a copy of the repo that Ray made for a working_dir "
                "runtime env, and the copy has no data/. Ray makes one when `serve run` "
                "starts under `uv run`. Start the API with `make serve`, or set "
                "RAY_ENABLE_UV_RUN_RUNTIME_ENV=0."
            )
        self._service = Service.load(settings)

    @api.get("/health")
    def health(self) -> HealthResponse:
        return self._service.health()

    @api.post("/forecast")
    def forecast(self, request: ForecastRequest) -> ForecastResponse:
        try:
            return self._service.forecast(request)
        except UnknownSeriesError:
            raise HTTPException(
                404, f"no forecast for item_id {request.item_id!r} at store_id {request.store_id!r}"
            ) from None
        except HorizonTooLongError as error:
            # In the shape of FastAPI's own 422s, so a client parses one error format.
            raise RequestValidationError(
                [
                    {
                        "type": "less_than_equal",
                        "loc": ("body", "horizon"),
                        "msg": str(error),
                        "input": request.horizon,
                    }
                ]
            ) from None

    @api.post("/plan")
    def plan(self, request: PlanRequest) -> PlanResponse:
        return self._service.plan(request)


app = CostCarbonApi.bind(get_settings())
