"""Run forecasting from the shell: `uv run python -m costcarbon.forecasting`.

Where it sits: the command-line entry point for step 2. It runs the same step function
(`steps.demand_forecast`) as the Dagster asset of that name. In: clean sales from step 1,
and `Settings` (horizon, data dir). Out: the fitted forecaster, the per-series model
selection report and the demand forecast, under the data dir, and a short summary on
stdout.

The summary sets the forecast next to the last `horizon` days of actual sales per
category. That is a sanity check on volume, not an accuracy score. A forecast whose
total is far off recent sales would mislead the plan however well it scores day by day.
"""

import pandas as pd

from costcarbon import steps
from costcarbon.config import get_settings


def main() -> None:
    settings = get_settings()
    paths = settings.paths
    horizon = settings.forecast_horizon

    selection, forecast = steps.demand_forecast(settings)

    # Only the summary needs actual sales: the volume check below.
    sales = pd.read_parquet(paths.clean_sales)
    recent = sales[sales["ds"] > sales["ds"].max() - pd.Timedelta(horizon, unit="D")]
    volume = (
        pd.DataFrame(
            {
                "forecast": forecast.groupby("cat_id")["y_hat"].sum(),
                f"last {horizon} days": recent.groupby("cat_id")["y"].sum(),
            }
        )
        .rename_axis(None)
        .round()
        .astype(int)
    )
    winners = selection["model"].value_counts()
    print(
        f"series:           {len(selection)}\n"
        f"chosen models:    {', '.join(f'{name} {count}' for name, count in winners.items())}\n"
        f"beat naive:       {selection['beats_naive'].sum()} of {len(selection)} series\n"
        f"holdout MAE:      {selection['mae'].mean():.3f} chosen, "
        f"{selection['naive_mae'].mean():.3f} naive (mean over series)\n"
        f"forecast days:    {forecast['ds'].min().date()} to {forecast['ds'].max().date()}\n"
        f"units by category:\n{volume.to_string()}\n"
        f"forecaster:       {paths.forecaster}\n"
        f"model selection:  {paths.model_selection}\n"
        f"demand forecast:  {paths.demand_forecast}"
    )


if __name__ == "__main__":
    main()
