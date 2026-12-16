"""The fitted forecaster: one refit model per series, saved so the API never trains.

Where it sits: the second half of step 2. In: clean sales and the selection table from
`backtest.select_models`. Out: a `Forecaster`, saved to `ArtifactPaths.forecaster`. The
pipeline calls `predict_all` to write the demand forecast the optimizer reads, and the
API (a later stage) loads the same file and calls `predict` for one series.

Why refit on the full history: the holdout's only job was to choose the model. Once it
has, leaving the held-out days out of the final fit would throw away the most recent
sales, which say the most about the days we forecast next.

Why pickle: it saves the fitted statsforecast objects as they are, with no file format of
our own to maintain. Two costs come with it. A pickle refers to the classes it holds by
name, so it only loads correctly with the statsforecast version that wrote it. The file
records that version and `load` refuses a mismatch. And loading a pickle can run any
code the file names, so only load files this pipeline wrote, never one from elsewhere.
"""

import pickle
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd
import statsforecast

from costcarbon.forecasting.models import make_model
from costcarbon.storage import write_bytes


class UnknownSeriesError(LookupError):
    """No series with this unique_id was fitted. The API will answer 404."""


class IncompatibleForecasterError(Exception):
    """The saved forecaster was written with another statsforecast version."""


class Forecaster:
    def __init__(self, series: pd.DataFrame) -> None:
        # One row per series, indexed by unique_id: the chosen model's name, the fitted
        # model, the last observed day, and the static columns (item_id, store_id, ...).
        self._series = series

    @classmethod
    def fit(cls, sales: pd.DataFrame, selection: pd.DataFrame) -> Self:
        chosen = selection.set_index("unique_id")["model"]
        rows = []
        # Models read y as a plain array and take its order as the order of days.
        for unique_id, history in sales.sort_values("ds").groupby("unique_id"):
            name = chosen[unique_id]
            rows.append(
                {
                    "model": name,
                    "fitted": make_model(name).fit(history["y"].to_numpy()),
                    "last_ds": history["ds"].iloc[-1],
                    **history.drop(columns=["ds", "y"]).iloc[0].to_dict(),
                }
            )
        return cls(pd.DataFrame(rows).set_index("unique_id"))

    def predict(self, unique_id: str, horizon: int) -> pd.DataFrame:
        """Daily forecasts (ds, y_hat) for the `horizon` days after the last observed day."""
        if horizon < 1:
            raise ValueError(f"horizon must be at least 1 day, got {horizon}")
        if unique_id not in self._series.index:
            raise UnknownSeriesError(unique_id)
        series = self._series.loc[unique_id]
        y_hat = series["fitted"].predict(horizon)["mean"]
        return pd.DataFrame(
            {
                "ds": pd.date_range(series["last_ds"] + pd.Timedelta(1, unit="D"), periods=horizon),
                # Demand is never negative. The four candidates cannot go below zero on
                # non-negative sales. A model added later can, such as a trend model on a
                # falling series, and the optimizer would read negative demand as stock a
                # store sends back.
                "y_hat": np.maximum(y_hat, 0.0),
            }
        )

    def predict_all(self, horizon: int) -> pd.DataFrame:
        """Forecasts for every series, with the model and static columns on each row.

        The static columns ride along so the optimizer can total demand per store and
        category without a join.
        """
        forecasts = pd.concat(
            [self.predict(uid, horizon).assign(unique_id=uid) for uid in self._series.index],
            ignore_index=True,
        )
        # The model's name, then the static columns.
        labels = self._series.drop(columns=["fitted", "last_ds"])
        return forecasts.merge(labels, left_on="unique_id", right_index=True)[
            ["unique_id", "ds", "y_hat", *labels.columns]
        ]

    def save(self, path: Path) -> None:
        # Two pickles back to back: the statsforecast version, then the forecaster. A
        # plain string unpickles without statsforecast, so `load` checks the version
        # before it touches any model object. Written atomically, so the API never
        # reads a half-written file.
        write_bytes(pickle.dumps(statsforecast.__version__) + pickle.dumps(self), path)

    @classmethod
    def load(cls, path: Path) -> Self:
        with path.open("rb") as file:
            written_with = pickle.load(file)
            if written_with != statsforecast.__version__:
                raise IncompatibleForecasterError(
                    f"{path} was written with statsforecast {written_with}, but "
                    f"{statsforecast.__version__} is installed. Rerun "
                    "`uv run python -m costcarbon.forecasting` to refit."
                )
            return pickle.load(file)
