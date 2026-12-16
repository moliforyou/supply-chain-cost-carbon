import pandas as pd

from costcarbon.forecasting.backtest import backtest, select_models
from fake_sales import clean_sales

MODEL_NAMES = ["CrostonClassic", "ADIDA", "IMAPA", "TSB", "Naive"]
HORIZON = 7


def test_backtest_scores_each_model_on_the_last_horizon_days_only():
    # Every model fit on a constant history forecasts that constant. So each model's
    # error comes only from where the hidden days differ from the history, and a split
    # in the wrong place would move the history's level into the forecast or the score.
    sales = clean_sales(
        {
            ("FOODS_1_001", "CA_1"): [1.0] * 21 + [3.0] * HORIZON,
            ("HOBBIES_1_001", "TX_1"): [2.0] * 21 + [0.0] * (HORIZON - 1) + [7.0],
        }
    )

    # Forecast 1 against 3 on all seven days: off by 2 each day. Forecast 2 against six
    # zeros and a 7: off by 2 six times and by 5 once.
    expected = pd.DataFrame(
        {
            "unique_id": ["FOODS_1_001_CA_1", "HOBBIES_1_001_TX_1"],
            **{name: [2.0, (6 * 2 + 5) / 7] for name in MODEL_NAMES},
        }
    )
    pd.testing.assert_frame_equal(backtest(sales, HORIZON), expected)


def test_selection_never_picks_the_baseline_and_otherwise_picks_the_lowest_mae():
    mae = pd.DataFrame(
        {
            "unique_id": ["naive_lowest", "tsb_lowest", "all_tied"],
            "CrostonClassic": [0.5, 0.9, 0.0],
            "ADIDA": [0.4, 0.8, 0.0],
            "IMAPA": [0.6, 0.7, 0.0],
            "TSB": [0.7, 0.2, 0.0],
            "Naive": [0.1, 1.0, 0.0],
        }
    )

    expected = pd.DataFrame(
        {
            "unique_id": ["naive_lowest", "tsb_lowest", "all_tied"],
            # A tie goes to the candidate listed first.
            "model": ["ADIDA", "TSB", "CrostonClassic"],
            "mae": [0.4, 0.2, 0.0],
            "naive_mae": [0.1, 1.0, 0.0],
            "beats_naive": [False, True, False],
        }
    )
    pd.testing.assert_frame_equal(select_models(mae), expected)
