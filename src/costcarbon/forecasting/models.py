"""The forecasting models: four intermittent-demand candidates and a naive baseline.

Where it sits: `backtest.py` scores every model here on a holdout, and `forecaster.py`
refits the model each series picked. In: nothing, this module only names models. Out:
`CANDIDATES` and `BASELINE`, by name, and `make_model`, which builds a fresh, unfitted
model from a name.

Why a registry: the model names are keys everywhere else. They name the backtest's MAE
columns, the `model` column of the selection table, and what the forecaster refits.
Adding a model is one line here, and nothing else branches on model names.

Intermittent demand. Most of our series sell zero units on most days (59% of all days in
the sample). Simple exponential smoothing (SES), the usual first model, forecasts a
weighted average of past days with the most weight on recent ones. On a mostly-zero
series it drops toward zero after every zero day and jumps after every sale, so it is
always reacting to the last few days. The models below treat "did it sell?" and "how much
did it sell?" as separate questions. Each forecasts one daily rate and repeats it for
every day of the horizon. None of them predicts which day the next sale lands on, only
how many units to expect per day on average, which is what a distribution plan needs.
"""

from collections.abc import Callable
from functools import partial
from typing import Any

from statsforecast.models import ADIDA, IMAPA, TSB, CrostonClassic, Naive

# A model class, or a class with some arguments already bound. Called, it returns a
# fresh, unfitted model with `.fit(y)` and `.predict(h)`.
ModelFactory = Callable[..., Any]

# Ties in the backtest go to the candidate listed first.
CANDIDATES: dict[str, ModelFactory] = {
    # Croston (1972). SES runs twice, once on the sizes of the nonzero sales and once on
    # the intervals between them, and only on days with a sale. The forecast is size
    # divided by interval: 4 units every 8 days is 0.5 units a day.
    "CrostonClassic": CrostonClassic,
    # Aggregate, then forecast. Sum the series into buckets as wide as the average gap
    # between sales, so most buckets contain a sale and the zeros mostly disappear. Then
    # run SES on the bucket totals and divide by the bucket width to get a daily rate.
    "ADIDA": ADIDA,
    # ADIDA at every bucket width from one day up to the average gap, averaged. No
    # single width has to be the right one.
    "IMAPA": IMAPA,
    # Teunter, Syntetos and Babai (2011). Smooths the sale size on days with a sale, like
    # Croston, and the probability of a sale on every day: 1 if it sold, 0 if not. The
    # forecast is probability times size. Croston only updates on sale days, so after the
    # last sale its forecast never changes. TSB lowers the probability every day without
    # a sale, so an item that stops selling decays toward zero. A series that sold 3
    # units on its first day and none in the 59 days since: Croston forecasts 3 units a
    # day, TSB 0.006.
    #
    # TSB has no default smoothing weights. 0.1 for both matches the fixed 0.1 that
    # CrostonClassic uses for its two smoothers, so the two differ only in the daily
    # probability update. Over a grid of 0.05 to 0.3 for each weight, TSB's mean holdout
    # MAE ranged from 0.89 to 0.96, and 0.1 and 0.1 scored 0.91. We did not take the
    # best grid point: that would let the holdout tune a model it then judges.
    "TSB": partial(TSB, alpha_d=0.1, alpha_p=0.1),
}

# Naive repeats the last observed value. It is the bar every model has to clear: a model
# that cannot beat "repeat yesterday" adds nothing. It is backtested and reported for
# every series, but never chosen. `backtest.select_models` explains why.
BASELINE = "Naive"

MODELS: dict[str, ModelFactory] = CANDIDATES | {BASELINE: Naive}


def make_model(name: str) -> Any:
    # alias=name makes the model's output column carry its registry name.
    return MODELS[name](alias=name)
