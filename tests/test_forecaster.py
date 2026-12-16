import pandas as pd
import pytest
import statsforecast
from statsforecast.models import ADIDA, IMAPA, TSB, CrostonClassic, RandomWalkWithDrift

from costcarbon.forecasting.forecaster import (
    Forecaster,
    IncompatibleForecasterError,
    UnknownSeriesError,
)
from costcarbon.forecasting.models import MODELS
from fake_sales import clean_sales

HORIZON = 7
# 30 days from 2016-01-01, so the last observed day is 2016-01-30.
SALES = clean_sales(
    {
        ("FOODS_1_001", "CA_1"): [0.0, 0.0, 3.0, 0.0, 1.0] * 6,
        ("FOODS_1_001", "TX_1"): [2.0, 0.0] * 15,
        ("HOBBIES_1_001", "CA_1"): [0.0, 0.0, 0.0, 5.0, 0.0, 0.0] * 5,
        ("HOUSEHOLD_1_001", "WI_1"): [1.0, 1.0, 0.0] * 10,
    }
)
FIRST_FORECAST_DAY = pd.Timestamp("2016-01-31")
# One series per candidate, each with statsforecast's own model to check against.
CHOSEN = {
    "FOODS_1_001_CA_1": ("CrostonClassic", CrostonClassic),
    "FOODS_1_001_TX_1": ("ADIDA", ADIDA),
    "HOBBIES_1_001_CA_1": ("IMAPA", IMAPA),
    "HOUSEHOLD_1_001_WI_1": ("TSB", lambda: TSB(alpha_d=0.1, alpha_p=0.1)),
}
SELECTION = pd.DataFrame(
    {"unique_id": list(CHOSEN), "model": [name for name, _ in CHOSEN.values()]}
)


@pytest.fixture
def forecaster() -> Forecaster:
    return Forecaster.fit(SALES, SELECTION)


def test_predict_is_the_chosen_model_fit_on_every_day_of_history():
    # Rows shuffled: the forecaster must restore day order itself.
    forecaster = Forecaster.fit(SALES.sample(frac=1, random_state=0), SELECTION)

    for unique_id, (_, new_model) in CHOSEN.items():
        history = SALES.loc[SALES["unique_id"] == unique_id, "y"].to_numpy()
        expected = new_model().fit(history).predict(HORIZON)["mean"]
        result = forecaster.predict(unique_id, HORIZON)
        assert result["y_hat"].to_numpy() == pytest.approx(expected), unique_id


def test_predict_returns_horizon_days_starting_the_day_after_the_last_observed_day(
    forecaster,
):
    result = forecaster.predict("FOODS_1_001_CA_1", HORIZON)

    assert list(result.columns) == ["ds", "y_hat"]
    assert list(result["ds"]) == list(pd.date_range(FIRST_FORECAST_DAY, periods=HORIZON))


def test_predict_all_covers_every_series_with_its_model_and_static_columns(forecaster):
    result = forecaster.predict_all(HORIZON)

    static = ["item_id", "store_id", "cat_id", "state_id"]
    assert list(result.columns) == ["unique_id", "ds", "y_hat", "model", *static]
    assert result.groupby("unique_id").size().to_dict() == dict.fromkeys(CHOSEN, HORIZON)
    labels = result.drop_duplicates("unique_id").set_index("unique_id")
    pd.testing.assert_frame_equal(
        labels[static], SALES.drop_duplicates("unique_id").set_index("unique_id")[static]
    )
    assert labels["model"].to_dict() == {uid: name for uid, (name, _) in CHOSEN.items()}
    # The file the optimizer reads and the API's single-series answer must agree.
    for unique_id in CHOSEN:
        rows = result.loc[result["unique_id"] == unique_id, ["ds", "y_hat"]]
        pd.testing.assert_frame_equal(
            rows.reset_index(drop=True), forecaster.predict(unique_id, HORIZON)
        )


def test_forecasts_are_never_negative_whatever_the_model(monkeypatch):
    # Drift continues the average daily change. Falling by 1 a day from 30 to 1, it
    # forecasts 0, -1, ..., -6, which would be negative demand.
    monkeypatch.setitem(MODELS, "Drift", RandomWalkWithDrift)
    falling = clean_sales({("FOODS_1_001", "CA_1"): [float(v) for v in range(30, 0, -1)]})
    selection = pd.DataFrame({"unique_id": ["FOODS_1_001_CA_1"], "model": ["Drift"]})

    result = Forecaster.fit(falling, selection).predict("FOODS_1_001_CA_1", HORIZON)

    assert result["y_hat"].tolist() == [0.0] * HORIZON


def test_unknown_series_raises(forecaster):
    with pytest.raises(UnknownSeriesError):
        forecaster.predict("FOODS_9_999_CA_1", HORIZON)


@pytest.mark.parametrize("horizon", [0, -1])
def test_horizon_below_one_day_raises(forecaster, horizon):
    with pytest.raises(ValueError):
        forecaster.predict("FOODS_1_001_CA_1", horizon)
    with pytest.raises(ValueError):
        forecaster.predict_all(horizon)


def test_save_then_load_gives_identical_forecasts(forecaster, tmp_path):
    path = tmp_path / "models" / "forecaster.pkl"
    forecaster.save(path)

    loaded = Forecaster.load(path)

    pd.testing.assert_frame_equal(loaded.predict_all(HORIZON), forecaster.predict_all(HORIZON))


def test_load_refuses_a_file_written_with_another_statsforecast_version(
    forecaster, tmp_path, monkeypatch
):
    path = tmp_path / "forecaster.pkl"
    forecaster.save(path)

    monkeypatch.setattr(statsforecast, "__version__", "0.0.1")
    with pytest.raises(IncompatibleForecasterError):
        Forecaster.load(path)
