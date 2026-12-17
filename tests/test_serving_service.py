import datetime as dt

import pandas as pd
import pytest
from pydantic import ValidationError

from costcarbon.emissions.coefficients import emission_coefficients
from costcarbon.emissions.factors import LocalFactors
from costcarbon.forecasting.forecaster import UnknownSeriesError
from costcarbon.optimization.demand import store_demand
from costcarbon.serving.service import (
    ForecastRequest,
    HealthResponse,
    HorizonTooLongError,
    MissingArtifactError,
    PlanRequest,
    Service,
)
from costcarbon.tradeoff.sweep import tradeoff_table
from fake_artifacts import NETWORK, settings_in, write_artifacts


@pytest.fixture
def settings(tmp_path):
    settings = settings_in(tmp_path)
    write_artifacts(settings)
    return settings


@pytest.fixture
def service(settings) -> Service:
    return Service.load(settings)


def saved_forecast(settings, unique_id: str) -> pd.DataFrame:
    forecast = pd.read_parquet(settings.paths.demand_forecast)
    return forecast[forecast["unique_id"] == unique_id]


def test_load_names_each_missing_file_and_says_to_run_the_pipeline(tmp_path):
    paths = settings_in(tmp_path).paths

    with pytest.raises(MissingArtifactError) as error:
        Service.load(settings_in(tmp_path))

    for path in (paths.forecaster, paths.demand_forecast, paths.network):
        assert str(path) in str(error.value)
    assert "make pipeline" in str(error.value)


def test_health_says_what_is_loaded(service):
    assert service.health() == HealthResponse(
        series=3, max_horizon_days=28, factor_source="local file emission_factors.csv"
    )


def test_forecast_is_the_pipelines_saved_forecast_for_the_series(service, settings):
    saved = saved_forecast(settings, "FOODS_1_001_TX_1")

    response = service.forecast(ForecastRequest(store_id="TX_1", item_id="FOODS_1_001", horizon=28))

    assert (response.store_id, response.item_id) == ("TX_1", "FOODS_1_001")
    assert response.model == "ADIDA"
    assert response.last_observed_day == dt.date(2016, 1, 30)
    assert [day.date for day in response.days] == [ds.date() for ds in saved["ds"]]
    # Exactly, not approximately: the same saved model gives the same numbers.
    assert [day.units for day in response.days] == saved["y_hat"].tolist()
    assert response.total_units == pytest.approx(saved["y_hat"].sum())


def test_a_shorter_horizon_returns_the_first_days_of_the_saved_forecast(service, settings):
    saved = saved_forecast(settings, "HOBBIES_1_001_CA_1").head(7)

    response = service.forecast(
        ForecastRequest(store_id="CA_1", item_id="HOBBIES_1_001", horizon=7)
    )

    assert [day.units for day in response.days] == saved["y_hat"].tolist()
    assert response.total_units == pytest.approx(saved["y_hat"].sum())


def test_a_horizon_past_the_backtest_is_refused(service):
    with pytest.raises(HorizonTooLongError, match="only 28 days ahead"):
        service.forecast(ForecastRequest(store_id="CA_1", item_id="FOODS_1_001", horizon=29))


def test_a_series_the_pipeline_did_not_forecast_is_unknown(service):
    with pytest.raises(UnknownSeriesError):
        service.forecast(ForecastRequest(store_id="WI_1", item_id="FOODS_1_001", horizon=7))


@pytest.mark.parametrize("horizon", [0, -3])
def test_a_horizon_under_one_day_is_not_a_request(horizon):
    with pytest.raises(ValidationError):
        ForecastRequest(store_id="CA_1", item_id="FOODS_1_001", horizon=horizon)


@pytest.mark.parametrize("price", [-1, 10_001, float("nan"), float("inf")])
def test_a_carbon_price_outside_0_to_10000_usd_per_t_is_not_a_request(price):
    with pytest.raises(ValidationError):
        PlanRequest(carbon_price_usd_per_t=price)


def test_plan_matches_the_tradeoff_report_at_the_same_price(service, settings):
    demand = store_demand(pd.read_parquet(settings.paths.demand_forecast))
    report = tradeoff_table(
        NETWORK,
        demand,
        emission_coefficients(NETWORK, LocalFactors()),
        [0, 400],
        time_limit_seconds=settings.solver_time_limit_seconds,
        mip_gap=settings.solver_mip_gap,
    )
    # Truck at 0, rail at 400: the price changes the plan, so the match means something.
    assert report["rail_share_of_inbound_units"].tolist() == pytest.approx([0, 1])

    for row in report.itertuples():
        response = service.plan(PlanRequest(carbon_price_usd_per_t=row.carbon_price_usd_per_t))

        assert response.cash_usd == pytest.approx(row.cash_usd)
        assert response.carbon_usd == pytest.approx(row.carbon_usd)
        assert response.total_t_co2e == pytest.approx(row.total_t_co2e)
        assert response.transport_t_co2e == pytest.approx(row.transport_t_co2e)
        assert response.purchased_goods_t_co2e == pytest.approx(row.purchased_goods_t_co2e)
        assert ", ".join(response.open_dcs) == row.open_dcs


def test_the_carbon_charge_is_the_price_on_the_plans_own_tonnes(service):
    response = service.plan(PlanRequest(carbon_price_usd_per_t=400))

    assert response.carbon_usd == pytest.approx(400 * response.total_t_co2e)
    # The note in network.json, which says the network is synthetic and where it came from.
    assert response.network_note == NETWORK.note


def test_serving_writes_nothing_to_the_data_dir(settings):
    def files() -> dict[str, bytes]:
        return {
            str(path): path.read_bytes() for path in settings.data_dir.rglob("*") if path.is_file()
        }

    before = files()
    service = Service.load(settings)
    service.health()
    service.forecast(ForecastRequest(store_id="CA_1", item_id="FOODS_1_001", horizon=28))
    service.plan(PlanRequest(carbon_price_usd_per_t=400))

    assert files() == before
