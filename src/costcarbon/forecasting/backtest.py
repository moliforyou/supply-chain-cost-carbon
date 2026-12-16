"""Backtesting and model selection: clean sales in, one chosen model per series out.

Where it sits: the first half of step 2. In: clean daily sales. Out: `backtest` gives
each model's error on held-out days, per series. `select_models` turns that into one
model per series, which `forecaster.py` refits and saves.

Why a backtest: a model's fit on the days it learned from says little about the days it
has not seen. So we hide the last `horizon` days of every series, fit each model on the
days before, forecast the hidden days, and compare with what actually sold. That is the
closest we can get to measuring the forecast the plan will use.

Why MAE (mean absolute error, the average of |actual - forecast| over the hidden days):
it is in the same units as sales, so "MAE 0.9" reads as "off by 0.9 units a day". And a
single spike day counts at its size, not its square as in RMSE, so one promotion day does
not decide which model wins.

One holdout window, as specified: one 28-day sample per series, so a lucky or unlucky
month can sway the pick. Rolling-origin backtesting (`n_windows` > 1 with a `step_size`)
would average over several cutoffs, and is the next step.
"""

import pandas as pd
from statsforecast import StatsForecast

from costcarbon.forecasting.models import BASELINE, CANDIDATES, MODELS, make_model


def backtest(sales: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """One row per unique_id, and one column per model with its holdout MAE."""
    # n_jobs=1: the whole backtest takes a fraction of a second at 150 series, less time
    # than starting worker processes would.
    engine = StatsForecast(models=[make_model(name) for name in MODELS], freq="D", n_jobs=1)
    # Only Nixtla's three columns. StatsForecast reads any other column as an external
    # regressor, and the string ids in item_id and the rest would make it fail.
    holdout = engine.cross_validation(h=horizon, df=sales[["unique_id", "ds", "y"]], n_windows=1)
    errors = holdout[list(MODELS)].sub(holdout["y"], axis=0).abs()
    return errors.groupby(holdout["unique_id"]).mean().reset_index()


def select_models(mae: pd.DataFrame) -> pd.DataFrame:
    """Per series, the candidate with the lowest holdout MAE, next to the baseline's MAE.

    The spec says "best model per series by MAE". We take the best candidate, and leave
    the baseline out of the running, because of a trap in MAE. MAE is lowest for a
    forecast at the median of what sold, and a series that sells nothing on most days
    has a median of zero. Naive repeats the last day, which is usually a zero day, so it
    often wins on MAE by forecasting no sales at all.

    Measured on our 150 series with all five models in the running: Naive won 76 series
    despite the worst mean MAE (1.35, the candidates about 0.90), 56 of the chosen
    forecasts were zero on all 28 days, and HOBBIES volume came out 57% below actual.
    A distribution plan built on that ships nothing to a store that keeps selling. With
    only the candidates in the running, mean MAE rises from 0.83 to 0.88, and every
    category lands within 5.1% of actual holdout volume. docs/DESIGN.md has the table.

    `beats_naive` still reports, per series, whether the chosen model beat the baseline.
    It did on 72 of 150 series. On 57 of the other 78, Naive forecast zero for all 28
    days, the same trap.
    """
    candidates = mae[list(CANDIDATES)]
    best_mae = candidates.min(axis=1)
    return pd.DataFrame(
        {
            "unique_id": mae["unique_id"],
            # idxmin keeps the first of equal values, so a tie goes to the candidate
            # listed first in CANDIDATES.
            "model": candidates.idxmin(axis=1),
            "mae": best_mae,
            "naive_mae": mae[BASELINE],
            "beats_naive": best_mae < mae[BASELINE],
        }
    )
