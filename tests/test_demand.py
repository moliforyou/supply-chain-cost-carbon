import pandas as pd

from costcarbon.optimization.demand import store_demand


def forecast(rows: list[tuple[str, str, list[float]]]) -> pd.DataFrame:
    """Daily forecasts keyed by (item_id, store_id), in the columns forecasting writes."""
    frames = [
        pd.DataFrame(
            {
                "unique_id": f"{item_id}_{store_id}",
                "ds": pd.date_range("2016-06-20", periods=len(y_hat), freq="D"),
                "y_hat": y_hat,
                "model": "TSB",
                "item_id": item_id,
                "store_id": store_id,
                "cat_id": item_id.split("_")[0],
                "state_id": store_id.split("_")[0],
            }
        )
        for item_id, store_id, y_hat in rows
    ]
    return pd.concat(frames, ignore_index=True)


def test_units_are_summed_over_the_horizon_and_scaled_to_every_m5_item_in_the_category():
    # Two FOODS items were sampled, so each stands for 1,437 / 2 = 718.5 FOODS items.
    # One HOBBIES item was sampled, so it stands for all 565.
    sample = forecast(
        [
            ("FOODS_1_001", "CA_1", [1.0, 1.0]),
            ("FOODS_1_002", "CA_1", [1.5, 0.5]),
            ("FOODS_1_001", "TX_1", [0.4, 0.6]),
            ("HOBBIES_1_001", "CA_1", [2.0, 0.0]),
            ("HOBBIES_1_001", "TX_1", [0.2, 0.4]),
        ]
    )

    result = store_demand(sample)

    expected = pd.DataFrame(
        {
            "store_id": ["CA_1", "CA_1", "TX_1", "TX_1"],
            "cat_id": ["FOODS", "HOBBIES", "FOODS", "HOBBIES"],
            # 4.0 x 718.5, 2.0 x 565, 1.0 x 718.5 rounded to a whole unit, 0.6 x 565.
            "units": [2874.0, 1130.0, 718.0, 339.0],
        }
    )
    pd.testing.assert_frame_equal(
        result.sort_values(["store_id", "cat_id"]).reset_index(drop=True), expected
    )
