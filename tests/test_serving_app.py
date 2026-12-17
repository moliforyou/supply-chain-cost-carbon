import socket
import warnings

import httpx
import pandas as pd
import pytest
import ray
from pydantic.warnings import PydanticDeprecatedSince20

from fake_artifacts import settings_in, write_artifacts

# Ray Serve 2.61's own config module passes extra keywords to pydantic.Field, which
# Pydantic 2 deprecates, 18 times at import. Not ours to fix. pytest applies a
# command-line `-W error` after pyproject's filterwarnings, so an ini entry cannot
# exempt it. The one import is exempted here instead, for that warning from that module.
with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore", category=PydanticDeprecatedSince20, module=r"ray\.serve\._private\.config"
    )
    from ray import serve

    from costcarbon.serving.app import CostCarbonApi

# ray.init starts a reaper process with a pipe to its stdin, and ray.shutdown stops the
# process without closing the pipe (Ray 2.61, `services.start_reaper`). Python warns
# when the pipe's file object is collected, at this module's teardown. Marks apply after
# `-W error`, so this one does exempt it: that message, as a ResourceWarning, here only.
pytestmark = pytest.mark.filterwarnings(
    r"ignore:unclosed file <_io.BufferedWriter name=\d+>:ResourceWarning"
)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    """The real app on a local Ray cluster, over temp artifacts, for every test here.

    Module-scoped because starting Ray and Serve takes seconds. A free port, so a
    `make serve` on 8000 does not collide with it.
    """
    settings = settings_in(tmp_path_factory.mktemp("data"))
    write_artifacts(settings)
    port = free_port()
    ray.init(num_cpus=2, include_dashboard=False)
    try:
        serve.start(http_options={"host": "127.0.0.1", "port": port})
        # A stopping replica waits 2 s by default for requests still in flight. None are
        # at teardown, and the wait was 2 of the 3.1 s serve.shutdown took.
        serve.run(CostCarbonApi.options(graceful_shutdown_wait_loop_s=0).bind(settings))
        with httpx.Client(base_url=f"http://127.0.0.1:{port}") as client:
            yield client, settings
    finally:
        serve.shutdown()
        ray.shutdown()


def test_health(api):
    client, _ = api

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "series": 3,
        "max_horizon_days": 28,
        "factor_source": "local file emission_factors.csv",
    }


def test_forecast_answers_with_the_saved_forecast(api):
    client, settings = api
    forecast = pd.read_parquet(settings.paths.demand_forecast)
    saved = forecast[forecast["unique_id"] == "FOODS_1_001_CA_1"]

    response = client.post(
        "/forecast", json={"store_id": "CA_1", "item_id": "FOODS_1_001", "horizon": 28}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "CrostonClassic"
    assert [day["units"] for day in body["days"]] == saved["y_hat"].tolist()


def test_forecast_for_an_unknown_series_is_404(api):
    client, _ = api

    response = client.post(
        "/forecast", json={"store_id": "WI_1", "item_id": "FOODS_1_001", "horizon": 7}
    )

    assert response.status_code == 404
    assert "WI_1" in response.json()["detail"]


def test_forecast_past_28_days_is_422_in_fastapis_own_error_shape(api):
    client, _ = api

    response = client.post(
        "/forecast", json={"store_id": "CA_1", "item_id": "FOODS_1_001", "horizon": 29}
    )

    assert response.status_code == 422
    [error] = response.json()["detail"]
    assert error["loc"] == ["body", "horizon"]
    assert "28 days" in error["msg"]


def test_plan_charges_the_price_on_its_own_tonnes(api):
    client, _ = api

    response = client.post("/plan", json={"carbon_price_usd_per_t": 400})

    assert response.status_code == 200
    body = response.json()
    assert body["carbon_usd"] == pytest.approx(400 * body["total_t_co2e"])
    assert list(body)[:2] == ["cash_usd", "carbon_usd"]


def test_a_negative_carbon_price_is_422(api):
    client, _ = api

    response = client.post("/plan", json={"carbon_price_usd_per_t": -1})

    assert response.status_code == 422
