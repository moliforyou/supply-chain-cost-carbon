"""The API's core: the pipeline's saved files in, answers to the three endpoints out.

Where it sits: under `serving/app.py`, the Ray Serve shell, and over the core packages.
It imports neither Ray nor FastAPI. In: `Settings`, whose `paths` name the files the
pipeline wrote. Out: a `Service` that loads those files once and answers /health,
/forecast and /plan as plain methods over the Pydantic models below. The app turns
each model into JSON and each domain error into an HTTP status. Tests call the methods
directly, with no server.

What it loads, and which step wrote it:

    forecaster.pkl            step 2 (demand_forecast)   one fitted model per series
    demand_forecast.parquet   step 2 (demand_forecast)   the forecast the plan is made from
    network.json              step 3 (network_plan)      the synthetic network
    emission_factors.csv      committed                  read through `factor_source`

Serving reads these and writes nothing. It never trains.

Why load saved models instead of retraining. Not for speed, at this size. Measured on
the 150 series, warm, three runs each: the backtest of five models takes 0.03 s, the
refit 0.03 s, and the whole forecasting step, files included, 0.10 s. Loading the files
takes 0.04 s once the libraries are imported (0.85 s in a fresh process). A /forecast
answer takes 0.14 ms in process and 2.2 ms over HTTP (median of 200). Retraining on
every request would make /forecast about 45 times slower, and it would still answer in
a tenth of a second. The reasons are about which answer the API gives:

- The saved model is the validated one. The backtest chose each series' model and
  measured its error on 28 held-out days. A model fit at request time was never
  scored by anything.
- The API agrees with the pipeline. /forecast returns, to the last digit, the rows of
  `demand_forecast.parquet`, and that file is what every plan is made from. Retraining
  on newer sales would serve a forecast no plan used.
- Serving needs no training data. The API process reads 1 MB of artifacts. It never
  touches clean sales, the M5 download, or the 4.4 GB that loading M5 takes.
- Fit cost grows with the data. Linear in series, the step would take about 20 s at
  M5's 30,490 series (inferred, not measured), on every request.

/plan does solve per request, because the carbon price is the request, and no file
could hold a plan for every price. One plan on the base network takes 0.06 to 0.09 s
in process, almost all of it in CBC.
"""

import datetime as dt
from dataclasses import dataclass
from typing import Literal, Self

import pandas as pd
from pydantic import BaseModel, Field, PositiveInt

from costcarbon.config import Settings
from costcarbon.emissions.coefficients import Coefficients, emission_coefficients
from costcarbon.emissions.estimate import estimate_emissions
from costcarbon.emissions.factors import factor_source
from costcarbon.forecasting.forecaster import Forecaster
from costcarbon.optimization.demand import store_demand
from costcarbon.optimization.model import CarbonPrice, CostBreakdown, plan_network
from costcarbon.optimization.network import Network


class MissingArtifactError(FileNotFoundError):
    """A file the API reads does not exist. The pipeline has not run, or ran elsewhere."""


class HorizonTooLongError(ValueError):
    """The request asks further ahead than the backtest measured. The API answers 422."""


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    series: int
    max_horizon_days: int
    # Where the emission factors came from: the committed file, or Climatiq.
    factor_source: str


class ForecastRequest(BaseModel):
    store_id: str
    item_id: str
    # Days ahead, from the day after the last day of sales. The upper bound is
    # `Settings.forecast_horizon`, which is configuration, so the service checks it.
    horizon: PositiveInt


class ForecastDay(BaseModel):
    date: dt.date
    units: float


class ForecastResponse(BaseModel):
    store_id: str
    item_id: str
    # The model the backtest chose for this series.
    model: str
    last_observed_day: dt.date
    days: list[ForecastDay]
    total_units: float


class PlanRequest(BaseModel):
    # USD per tonne CO2e. The cap is not a policy limit. On this network the plan stops
    # changing past about 2,400 USD/t (docs/DESIGN.md, "Cost vs carbon trade-off"), so a
    # higher price only scales the carbon charge. And CBC stops within a relative gap,
    # 0.01% of the objective by default. At 10,000 USD/t the base plan's carbon charge is
    # about four times its cash cost, and 0.01% is about 1,800 USD. At 10^9 USD/t it
    # would be 145 million USD, 40 times the whole cash cost, so cash could not shape
    # the plan at all.
    carbon_price_usd_per_t: float = Field(ge=0, le=10_000)


class PlanResponse(BaseModel):
    """One plan for the synthetic network in network.json, at the requested carbon price.

    It leads with `cash_usd`, what the plan pays. `carbon_usd` is the internal carbon
    charge: the price x the plan's t CO2e, a shadow price nobody pays. The solver
    minimized their sum, and that sum is left out on purpose, so nobody reads the
    carbon charge as cost.
    """

    cash_usd: float
    carbon_usd: float
    carbon_price_usd_per_t: float
    # Scored by `emissions.estimate` with the coefficients the objective priced, so the
    # tonnes here are the tonnes the solver traded against.
    total_t_co2e: float
    transport_t_co2e: float
    purchased_goods_t_co2e: float
    open_dcs: list[str]
    costs: CostBreakdown
    solver_status: str
    # (plan cost - best bound) / plan cost. None if CBC gave no bound.
    mip_gap: float | None
    solve_seconds: float
    # From network.json. It says the network is synthetic and what it was made from.
    network_note: str


@dataclass(frozen=True)
class Service:
    """Everything the API holds in memory, loaded once and never changed.

    Frozen, and nothing below mutates what it holds, so concurrent requests on one
    replica can share it without locks.
    """

    settings: Settings
    forecaster: Forecaster
    # The model each series got, by unique_id, as the forecast file records it.
    models: dict[str, str]
    network: Network
    # Units per store and category: what every plan must deliver.
    demand: pd.DataFrame
    coefficients: Coefficients

    @classmethod
    def load(cls, settings: Settings) -> Self:
        paths = settings.paths
        needed = (paths.forecaster, paths.demand_forecast, paths.network)
        missing = [str(path) for path in needed if not path.exists()]
        if missing:
            raise MissingArtifactError(
                f"the API reads what the pipeline wrote, and these files are missing: "
                f"{', '.join(missing)}. Run `make pipeline` first."
            )
        forecast = pd.read_parquet(paths.demand_forecast)
        network = Network.model_validate_json(paths.network.read_bytes())
        return cls(
            settings=settings,
            forecaster=Forecaster.load(paths.forecaster),
            models=forecast.groupby("unique_id")["model"].first().to_dict(),
            network=network,
            demand=store_demand(forecast),
            coefficients=emission_coefficients(network, factor_source(settings)),
        )

    def health(self) -> HealthResponse:
        return HealthResponse(
            series=len(self.models),
            max_horizon_days=self.settings.forecast_horizon,
            factor_source=self.coefficients.factors.source,
        )

    def forecast(self, request: ForecastRequest) -> ForecastResponse:
        """Raises `UnknownSeriesError` for a series the pipeline did not forecast."""
        max_days = self.settings.forecast_horizon
        if request.horizon > max_days:
            raise HorizonTooLongError(
                f"horizon is {request.horizon} days, but the backtest measured forecast "
                f"accuracy only {max_days} days ahead"
            )
        unique_id = f"{request.item_id}_{request.store_id}"
        days = self.forecaster.predict(unique_id, request.horizon)
        return ForecastResponse(
            store_id=request.store_id,
            item_id=request.item_id,
            model=self.models[unique_id],
            # The forecaster starts the day after the last day it was fit on.
            last_observed_day=(days["ds"].iloc[0] - pd.Timedelta(1, unit="D")).date(),
            days=[
                ForecastDay(date=ds.date(), units=units)
                for ds, units in zip(days["ds"], days["y_hat"], strict=True)
            ],
            total_units=days["y_hat"].sum(),
        )

    def plan(self, request: PlanRequest) -> PlanResponse:
        """Re-plan the network at the requested carbon price and score its emissions.

        The same two calls as one row of `tradeoff.sweep.tradeoff_table`, so a price
        in the trade-off report gets the same plan here.
        """
        plan = plan_network(
            self.network,
            self.demand,
            time_limit_seconds=self.settings.solver_time_limit_seconds,
            mip_gap=self.settings.solver_mip_gap,
            carbon=CarbonPrice(request.carbon_price_usd_per_t, self.coefficients),
        )
        emissions = estimate_emissions(plan.flows, self.network, self.coefficients)
        summary = plan.summary
        return PlanResponse(
            cash_usd=summary.costs.cash_usd,
            carbon_usd=summary.costs.carbon_usd,
            carbon_price_usd_per_t=summary.carbon_price_usd_per_t,
            total_t_co2e=emissions.total_t_co2e,
            transport_t_co2e=emissions.transport_t_co2e,
            purchased_goods_t_co2e=emissions.purchased_goods_t_co2e,
            open_dcs=summary.open_dcs,
            costs=summary.costs,
            solver_status=summary.solver_status,
            mip_gap=summary.mip_gap,
            solve_seconds=summary.solve_seconds,
            network_note=self.network.note,
        )
